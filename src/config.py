import os
from dotenv import load_dotenv

# Load file .env
load_dotenv()

# Lấy biến môi trường
PERSIST_DIR = os.getenv("PERSIST_DIR")
EMBED_MODEL = os.getenv("EMBED_MODEL")
LLM_MODEL = os.getenv("LLM_MODEL")
PDFS_DIR = os.getenv("PDFS_DIR")

