"""File and document processing tools for AgentFlow Studio."""

import os
from langchain_core.tools import tool


@tool(description="Read content from a local file. Supports .txt, .md, .py, .json, .csv files.")
async def read_file_tool(file_path: str, encoding: str = "utf-8") -> str:
    """Read content from a local file.
    
    Args:
        file_path: Path to the file to read
        encoding: File encoding (default: utf-8)
        
    Returns:
        File content as string, or error message
    """
    try:
        if not os.path.exists(file_path):
            return f"Error: File not found at {file_path}"
        
        if not os.path.isfile(file_path):
            return f"Error: {file_path} is not a file"
        
        # Check file size (limit to 1MB for safety)
        file_size = os.path.getsize(file_path)
        if file_size > 1_000_000:
            return f"Error: File too large ({file_size} bytes). Maximum size is 1MB."
        
        with open(file_path, "r", encoding=encoding) as f:
            content = f.read()
        
        file_ext = os.path.splitext(file_path)[1]
        return f"File: {os.path.basename(file_path)}\nType: {file_ext}\nSize: {file_size} bytes\n\n--- Content ---\n{content}"
    
    except UnicodeDecodeError:
        return f"Error: Cannot decode file with {encoding} encoding. Try a different encoding."
    except Exception as e:
        return f"Error reading file: {str(e)}"


@tool(description="Parse and extract text from a PDF file. Returns all text content from the PDF.")
async def parse_pdf_tool(file_path: str) -> str:
    """Parse and extract text from a PDF file.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        Extracted text content, or error message
    """
    try:
        import fitz  # PyMuPDF
        
        if not os.path.exists(file_path):
            return f"Error: PDF file not found at {file_path}"
        
        doc = fitz.open(file_path)
        total_pages = len(doc)
        
        all_text = []
        for page_num in range(min(total_pages, 50)):  # Limit to 50 pages
            page = doc[page_num]
            text = page.get_text()
            if text.strip():
                all_text.append(f"--- Page {page_num + 1} ---\n{text}")
        
        doc.close()
        
        result = f"PDF: {os.path.basename(file_path)}\nPages: {total_pages} (extracted {min(total_pages, 50)})\n\n"
        result += "\n\n".join(all_text)
        
        if total_pages > 50:
            result += f"\n\n[Note: Only first 50 of {total_pages} pages were extracted]"
        
        return result
    
    except ImportError:
        return "PDF parsing not available. Please install PyMuPDF: pip install pymupdf"
    except Exception as e:
        return f"Error parsing PDF: {str(e)}"
