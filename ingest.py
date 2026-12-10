"""Indexing stage"""

from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag import collection, embed

CHUNK_SIZE = 350
CHUNK_OVERLAP = 60
