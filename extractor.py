"""
Bill Data Extraction Service
Uses Google Gemini Vision to extract line items from bill images/PDFs.
"""
import base64
import io
import json
import os
import re
from typing import List
from urllib.parse import unquote

import httpx
import google.generativeai as genai
from pdf2image import convert_from_bytes
from PIL import Image

from models import BillItem, DiscountItem, SingleBill, PageLineItems, TokenUsage, ExtractedData


# System prompt for bill extraction
EXTRACTION_SYSTEM_PROMPT = """You are an expert bill/invoice data extraction assistant. Your PRIMARY task is to extract ALL LINE ITEMS from the provided bill image.

CRITICAL - YOU MUST EXTRACT LINE ITEMS:
- Look for tables, lists, or rows containing services, medicines, procedures, charges
- Each row in a billing table is a LINE ITEM - extract ALL of them
- Common column headers: Description, Particulars, Item, Service, Qty, Rate, Amount, Total
- Extract EVERY single item/service/medicine/charge listed in the bill

WHAT ARE LINE ITEMS (bill_items)?
- Hospital services (Room charges, ICU charges, OT charges, Nursing, Doctor visits)
- Medicines and drugs (tablets, injections, IV fluids, syrups)
- Medical procedures (X-ray, CT scan, MRI, Blood tests, ECG)
- Consumables (gloves, syringes, bandages, masks)
- Any row with a name/description and an amount

WHAT ARE DISCOUNTS (discount_items)?
- Only items explicitly labeled as: Discount, Concession, Rebate, Less, Deduction, Waiver
- These reduce the total bill amount
- Report discount amounts as POSITIVE numbers

IMPORTANT RULES:
1. Extract EVERY line item from EVERY table in the bill
2. Do NOT skip any items - scan the entire image thoroughly  
3. If quantity is not shown, use 1
4. If rate is not shown, use the same value as amount
5. Extract totals (subtotal, discount, final) from the bill summary section

OUTPUT FORMAT - Return ONLY valid JSON:
{
    "page_type": "Bill Detail" | "Final Bill" | "Pharmacy",
    "bills": [
        {
            "bill_id": "1",
            "bill_number": "invoice number or null",
            "patient_name": "patient name or null",
            "bill_date": "date or null",
            "bill_items": [
                {
                    "item_name": "Room Charges - General Ward",
                    "item_amount": 5000.00,
                    "item_rate": 1000.00,
                    "item_quantity": 5
                },
                {
                    "item_name": "Medicine - Paracetamol 500mg",
                    "item_amount": 50.00,
                    "item_rate": 5.00,
                    "item_quantity": 10
                }
            ],
            "discount_items": [
                {
                    "discount_name": "10% Discount",
                    "discount_amount": 500.00
                }
            ],
            "subtotal_from_bill": 27000.00,
            "discount_from_bill": 1600.00,
            "final_total_from_bill": 25400.00
        }
    ]
}

REMEMBER: The bill_items array should contain ALL items from the bill. If you see a table with 10 rows, extract all 10 items. Missing items is a FAILURE.

Return ONLY the JSON object, no other text."""


class BillExtractor:
    """Handles bill extraction using Google Gemini Vision."""
    
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
    
    def reset_token_count(self):
        """Reset token counters for a new extraction."""
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
    
    def get_token_usage(self) -> TokenUsage:
        """Get current token usage."""
        return TokenUsage(
            total_tokens=self.total_tokens,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens
        )
    
    def _image_to_pil(self, image: Image.Image) -> Image.Image:
        """Ensure image is in RGB format."""
        if image.mode in ('RGBA', 'LA', 'P'):
            image = image.convert('RGB')
        return image
    
    def _extract_json_from_response(self, text: str) -> dict:
        """Extract JSON from LLM response, handling markdown code blocks."""
        # Try to find JSON in code blocks
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
        if json_match:
            text = json_match.group(1).strip()
        
        # Try to parse as JSON
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in the text
            start = text.find('{')
            end = text.rfind('}') + 1
            if start != -1 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
        
        # Return empty structure if parsing fails
        return {"page_type": "Bill Detail", "bill_items": []}
    
    def extract_from_image(self, image: Image.Image, page_no: int) -> PageLineItems:
        """Extract line items from a single image."""
        # Ensure RGB format
        image = self._image_to_pil(image)
        
        # Create the prompt
        prompt = f"{EXTRACTION_SYSTEM_PROMPT}\n\nExtract all line items from this bill image (Page {page_no}). Return ONLY valid JSON."
        
        # Call Gemini Vision API
        response = self.model.generate_content([prompt, image])
        
        # Track token usage (Gemini provides usage metadata)
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            usage = response.usage_metadata
            prompt_tokens = getattr(usage, 'prompt_token_count', 0) or 0
            output_tokens = getattr(usage, 'candidates_token_count', 0) or 0
            self.input_tokens += prompt_tokens
            self.output_tokens += output_tokens
            self.total_tokens += prompt_tokens + output_tokens
        
        # Parse response
        response_text = response.text if response.text else ""
        extracted = self._extract_json_from_response(response_text)
        
        # Process bills from the response
        bills_data = extracted.get("bills", [])
        
        # Handle legacy format (no "bills" array) - convert to new format
        if not bills_data and (extracted.get("bill_items") or extracted.get("discount_items")):
            bills_data = [{
                "bill_id": "1",
                "bill_number": None,
                "patient_name": None,
                "bill_date": None,
                "bill_items": extracted.get("bill_items", []),
                "discount_items": extracted.get("discount_items", [])
            }]
        
        # Build SingleBill objects
        bills = []
        all_bill_items = []
        all_discount_items = []
        total_subtotal = 0
        total_discount = 0
        
        for idx, bill_data in enumerate(bills_data, start=1):
            # Build bill items
            bill_items = []
            for item in bill_data.get("bill_items", []):
                try:
                    bi = BillItem(
                        item_name=str(item.get("item_name", "")),
                        item_amount=float(item.get("item_amount", 0)),
                        item_rate=float(item.get("item_rate", 0)),
                        item_quantity=float(item.get("item_quantity", 1))
                    )
                    bill_items.append(bi)
                    all_bill_items.append(bi)
                except (ValueError, TypeError):
                    continue
            
            # Build discount items
            discount_items = []
            for item in bill_data.get("discount_items", []):
                try:
                    discount_amount = abs(float(item.get("discount_amount", 0)))
                    if discount_amount > 0:
                        di = DiscountItem(
                            discount_name=str(item.get("discount_name", "Discount")),
                            discount_amount=discount_amount
                        )
                        discount_items.append(di)
                        all_discount_items.append(di)
                except (ValueError, TypeError):
                    continue
            
            # Calculate bill totals - use values from bill if available, otherwise calculate
            calculated_subtotal = sum(item.item_amount for item in bill_items)
            calculated_discount = sum(item.discount_amount for item in discount_items)
            
            # Use bill values if provided, otherwise use calculated values
            subtotal_from_bill = bill_data.get("subtotal_from_bill")
            discount_from_bill = bill_data.get("discount_from_bill")
            final_total_from_bill = bill_data.get("final_total_from_bill")
            
            # Determine final values with proper priority
            # Priority: Use bill values > Calculate from items
            
            # Get discount first (most reliable)
            if discount_from_bill is not None and discount_from_bill > 0:
                discount = float(discount_from_bill)
            else:
                discount = calculated_discount
            
            # Determine subtotal and final_total
            # If we have both from bill, use them
            if subtotal_from_bill is not None and subtotal_from_bill > 0:
                subtotal = float(subtotal_from_bill)
            elif final_total_from_bill is not None and final_total_from_bill > 0:
                # If we only have final_total, calculate subtotal = final_total + discount
                subtotal = float(final_total_from_bill) + discount
            elif calculated_subtotal > 0:
                subtotal = calculated_subtotal
            else:
                # Fallback: if we have discount but no items, subtotal might be in final_total
                subtotal = 0
            
            # Determine final total
            if final_total_from_bill is not None and final_total_from_bill > 0:
                final_total = float(final_total_from_bill)
            elif subtotal > 0:
                final_total = subtotal - discount
            else:
                final_total = 0 - discount  # Edge case: only discount, no items
            
            # Ensure final_total is not negative (unless it's intentional)
            # If subtotal is 0 but we have a final_total from bill, use it as subtotal too
            if subtotal == 0 and final_total > 0:
                subtotal = final_total + discount
            
            total_subtotal += subtotal
            total_discount += discount
            
            bills.append(SingleBill(
                bill_id=str(bill_data.get("bill_id", idx)),
                bill_number=bill_data.get("bill_number"),
                patient_name=bill_data.get("patient_name"),
                bill_date=bill_data.get("bill_date"),
                bill_items=bill_items,
                discount_items=discount_items,
                subtotal=round(subtotal, 2),
                total_discount=round(discount, 2),
                final_total=round(final_total, 2)
            ))
        
        return PageLineItems(
            page_no=str(page_no),
            page_type=extracted.get("page_type", "Bill Detail"),
            bills=bills,
            bill_items=all_bill_items,
            discount_items=all_discount_items,
            subtotal=round(total_subtotal, 2),
            total_discount=round(total_discount, 2),
            final_total=round(total_subtotal - total_discount, 2),
            bill_count=len(bills)
        )
    
    async def download_document(self, url: str) -> bytes:
        """Download document from URL."""
        # Clean URL - remove any whitespace that might have been added
        clean_url = url.strip().replace(' ', '')
        
        # Don't decode if URL doesn't have encoded characters that need decoding
        # This preserves the original Azure SAS token signature
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            response = await client.get(clean_url)
            response.raise_for_status()
            return response.content
    
    def convert_pdf_to_images(self, pdf_bytes: bytes) -> List[Image.Image]:
        """Convert PDF bytes to list of PIL Images."""
        return convert_from_bytes(pdf_bytes, dpi=200)
    
    def is_pdf(self, content: bytes) -> bool:
        """Check if content is a PDF."""
        return content[:4] == b'%PDF'
    
    async def extract_from_document(self, document_url: str) -> ExtractedData:
        """Extract line items from a document URL (PDF or image)."""
        self.reset_token_count()
        
        # Download document
        content = await self.download_document(document_url)
        
        # Convert to images
        if self.is_pdf(content):
            images = self.convert_pdf_to_images(content)
        else:
            # Assume it's an image
            image = Image.open(io.BytesIO(content))
            images = [image]
        
        # Extract from each page
        pagewise_line_items = []
        total_item_count = 0
        total_discount_count = 0
        total_bill_count = 0
        grand_subtotal = 0
        grand_discount = 0
        
        for page_no, image in enumerate(images, start=1):
            page_data = self.extract_from_image(image, page_no)
            if page_data.bill_items or page_data.discount_items or page_data.bills:
                pagewise_line_items.append(page_data)
                total_item_count += len(page_data.bill_items)
                total_discount_count += len(page_data.discount_items)
                total_bill_count += page_data.bill_count
                grand_subtotal += page_data.subtotal
                grand_discount += page_data.total_discount
        
        grand_total = grand_subtotal - grand_discount
        
        return ExtractedData(
            pagewise_line_items=pagewise_line_items,
            total_item_count=total_item_count,
            total_discount_count=total_discount_count,
            total_bill_count=total_bill_count,
            grand_subtotal=round(grand_subtotal, 2),
            grand_discount=round(grand_discount, 2),
            grand_total=round(grand_total, 2)
        )
