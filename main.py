"""
Bill Data Extraction API
FastAPI application for extracting line items from bill documents.
"""
import io
import os
from contextlib import asynccontextmanager
from typing import Union

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pdf2image import convert_from_bytes

from models import (
    ExtractBillRequest,
    ExtractBillSuccessResponse,
    ExtractBillErrorResponse,
    TokenUsage,
    ExtractedData
)
from extractor import BillExtractor

# Load environment variables
load_dotenv()

# Global extractor instance
extractor: BillExtractor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global extractor
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is required")
    
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    extractor = BillExtractor(api_key=api_key, model=model)
    
    yield
    
    # Cleanup if needed
    extractor = None


# Create FastAPI app
app = FastAPI(
    title="Bill Data Extraction API",
    description="API for extracting line items from bill/invoice documents using AI",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for the UI
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    """Redirect to the test UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/index.html")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/extract-bill-upload", response_model=None)
async def extract_bill_upload(file: UploadFile = File(...)):
    """
    Extract bill line items from an uploaded file.
    
    Accepts a PDF or image file upload and returns structured bill data.
    Use this endpoint to test with local files.
    """
    global extractor
    
    try:
        # Read file content
        content = await file.read()
        
        # Reset token count
        extractor.reset_token_count()
        
        # Convert to images based on file type
        if content[:4] == b'%PDF':
            images = convert_from_bytes(content, dpi=200)
        else:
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
            page_data = extractor.extract_from_image(image, page_no)
            if page_data.bill_items or page_data.discount_items or page_data.bills:
                pagewise_line_items.append(page_data)
                total_item_count += len(page_data.bill_items)
                total_discount_count += len(page_data.discount_items)
                total_bill_count += page_data.bill_count
                grand_subtotal += page_data.subtotal
                grand_discount += page_data.total_discount
        
        grand_total = grand_subtotal - grand_discount
        
        extracted_data = ExtractedData(
            pagewise_line_items=pagewise_line_items,
            total_item_count=total_item_count,
            total_discount_count=total_discount_count,
            total_bill_count=total_bill_count,
            grand_subtotal=round(grand_subtotal, 2),
            grand_discount=round(grand_discount, 2),
            grand_total=round(grand_total, 2)
        )
        token_usage = extractor.get_token_usage()
        
        return ExtractBillSuccessResponse(
            is_success=True,
            token_usage=token_usage,
            data=extracted_data
        )
    
    except Exception as e:
        print(f"Error processing upload: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "is_success": False,
                "message": f"Failed to process document: {str(e)}"
            }
        )


@app.post(
    "/extract-bill-data",
    response_model=ExtractBillSuccessResponse,
    responses={
        400: {"model": ExtractBillErrorResponse},
        500: {"model": ExtractBillErrorResponse}
    }
)
async def extract_bill_data(request: ExtractBillRequest) -> Union[ExtractBillSuccessResponse, JSONResponse]:
    """
    Extract bill line items from a document.
    
    Accepts a document URL (PDF or image) and returns structured bill data
    including all line items with their amounts, rates, and quantities.
    """
    global extractor
    
    if not request.document:
        return JSONResponse(
            status_code=400,
            content={
                "is_success": False,
                "message": "Document URL is required"
            }
        )
    
    try:
        # Extract data from document
        extracted_data = await extractor.extract_from_document(request.document)
        token_usage = extractor.get_token_usage()
        
        return ExtractBillSuccessResponse(
            is_success=True,
            token_usage=token_usage,
            data=extracted_data
        )
    
    except Exception as e:
        error_message = str(e)
        
        # Handle specific error types
        if "Invalid URL" in error_message or "URL" in error_message:
            return JSONResponse(
                status_code=400,
                content={
                    "is_success": False,
                    "message": f"Invalid document URL: {error_message}"
                }
            )
        
        # Log the error for debugging
        print(f"Error processing document: {error_message}")
        
        return JSONResponse(
            status_code=500,
            content={
                "is_success": False,
                "message": "Failed to process document. Internal server error occurred"
            }
        )


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "3000"))
    
    uvicorn.run(app, host=host, port=port)
