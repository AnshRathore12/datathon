"""
Bill Data Extraction API - Pydantic Models
Defines request/response schemas matching the required API specification.
"""
from typing import List, Optional
from pydantic import BaseModel, Field


class BillItem(BaseModel):
    """Individual line item from a bill."""
    item_name: str = Field(..., description="Name of the item exactly as mentioned in the bill")
    item_amount: float = Field(..., description="Net amount of the item post discounts")
    item_rate: float = Field(..., description="Rate per unit exactly as mentioned in the bill")
    item_quantity: float = Field(..., description="Quantity exactly as mentioned in the bill")


class DiscountItem(BaseModel):
    """Discount line item from a bill."""
    discount_name: str = Field(..., description="Name/description of the discount")
    discount_amount: float = Field(..., description="Discount amount (positive value)")


class SingleBill(BaseModel):
    """A single bill extracted from a page (a page may contain multiple bills)."""
    bill_id: str = Field(..., description="Unique identifier for this bill within the page")
    bill_number: Optional[str] = Field(None, description="Bill/Invoice number if visible")
    patient_name: Optional[str] = Field(None, description="Patient name if visible")
    bill_date: Optional[str] = Field(None, description="Bill date if visible")
    bill_items: List[BillItem] = Field(default_factory=list, description="Array of line items")
    discount_items: List[DiscountItem] = Field(default_factory=list, description="Array of discount items")
    subtotal: float = Field(0, description="Subtotal before discounts")
    total_discount: float = Field(0, description="Total discount amount")
    final_total: float = Field(0, description="Final total after discounts")


class PageLineItems(BaseModel):
    """Line items grouped by page - may contain multiple bills."""
    page_no: str = Field(..., description="Page number")
    page_type: str = Field(..., description="Type of page: 'Bill Detail', 'Final Bill', or 'Pharmacy'")
    bills: List[SingleBill] = Field(default_factory=list, description="Array of bills on this page")
    # Legacy fields for backward compatibility
    bill_items: List[BillItem] = Field(default_factory=list, description="All line items from all bills (flattened)")
    discount_items: List[DiscountItem] = Field(default_factory=list, description="All discount items (flattened)")
    subtotal: float = Field(0, description="Combined subtotal before discounts")
    total_discount: float = Field(0, description="Combined total discount amount")
    final_total: float = Field(0, description="Combined final total after discounts")
    bill_count: int = Field(1, description="Number of separate bills on this page")


class TokenUsage(BaseModel):
    """Token usage information from LLM calls."""
    total_tokens: int = Field(0, description="Total tokens used across all LLM calls")
    input_tokens: int = Field(0, description="Total input tokens used")
    output_tokens: int = Field(0, description="Total output tokens used")


class ExtractedData(BaseModel):
    """Extracted bill data."""
    pagewise_line_items: List[PageLineItems] = Field(default_factory=list, description="Items grouped by page")
    total_item_count: int = Field(0, description="Total count of items across all pages")
    total_discount_count: int = Field(0, description="Total count of discount items")
    total_bill_count: int = Field(0, description="Total number of separate bills detected")
    grand_subtotal: float = Field(0, description="Grand subtotal before all discounts")
    grand_discount: float = Field(0, description="Total discount amount across all pages")
    grand_total: float = Field(0, description="Final grand total after all discounts")


class ExtractBillRequest(BaseModel):
    """Request body for bill extraction."""
    document: str = Field(..., description="URL to the document image/PDF to process")


class ExtractBillSuccessResponse(BaseModel):
    """Successful response from bill extraction."""
    is_success: bool = True
    token_usage: TokenUsage
    data: ExtractedData


class ExtractBillErrorResponse(BaseModel):
    """Error response from bill extraction."""
    is_success: bool = False
    message: str = Field(..., description="Descriptive error message")
