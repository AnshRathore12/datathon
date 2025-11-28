"""
Test script for Bill Extraction API.
Run this after starting the server to verify functionality.
"""
import httpx
import json
import sys

# Test URLs - replace with actual sample URLs
TEST_URLS = [
    "https://hackrx.blob.core.windows.net/assets/datathon-IIT/sample_2.png?sv=2025-07-05&spr=https&st=2025-11-24T14%3A13%3A22Z&se=2026-11-25T14%3A13%3A00Z&sr=b&sp=r&sig=WFJYfNw0PJdZOpOYlsoAW0XujYGG1x2HSbcDREiFXSU%3D"
]

BASE_URL = "http://localhost:3000"


def test_health():
    """Test health endpoint."""
    print("Testing /health endpoint...")
    response = httpx.get(f"{BASE_URL}/health")
    assert response.status_code == 200, f"Health check failed: {response.text}"
    print("✓ Health check passed\n")


def test_extract_bill_data(document_url: str):
    """Test bill extraction endpoint."""
    print(f"Testing /extract-bill-data with URL: {document_url[:50]}...")
    
    response = httpx.post(
        f"{BASE_URL}/extract-bill-data",
        json={"document": document_url},
        timeout=120.0  # 2 minutes timeout for large documents
    )
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"✓ Success!")
        print(f"  is_success: {data.get('is_success')}")
        print(f"  Token Usage: {data.get('token_usage')}")
        print(f"  Total Items: {data.get('data', {}).get('total_item_count', 0)}")
        
        # Print page-wise summary
        for page in data.get('data', {}).get('pagewise_line_items', []):
            print(f"  Page {page['page_no']} ({page['page_type']}): {len(page['bill_items'])} items")
            for item in page['bill_items'][:3]:  # Show first 3 items
                print(f"    - {item['item_name']}: ₹{item['item_amount']}")
            if len(page['bill_items']) > 3:
                print(f"    ... and {len(page['bill_items']) - 3} more items")
    else:
        print(f"✗ Failed: {response.text}")
    
    print()
    return response.json()


def test_invalid_url():
    """Test with invalid URL."""
    print("Testing with invalid URL...")
    response = httpx.post(
        f"{BASE_URL}/extract-bill-data",
        json={"document": "invalid-url"},
        timeout=30.0
    )
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
    print()


def main():
    print("=" * 60)
    print("Bill Extraction API Test Suite")
    print("=" * 60)
    print()
    
    try:
        # Test health endpoint
        test_health()
        
        # Test extraction with sample URLs
        for url in TEST_URLS:
            test_extract_bill_data(url)
        
        # Test error handling
        test_invalid_url()
        
        print("=" * 60)
        print("All tests completed!")
        print("=" * 60)
        
    except httpx.ConnectError:
        print("ERROR: Cannot connect to server. Make sure the server is running at", BASE_URL)
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
