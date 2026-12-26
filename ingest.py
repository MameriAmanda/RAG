import json
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
def split(text , size =80 , overlap =20):
    words = text.split()
    pieces = []
    for start in range ( 0 ,len(words),size-overlap):
        pieces.append(" ".join(words[start:start+size]))
        if size+start>=len(words):
            break
    return pieces
def main():
    chuncks = []
    for pdf in Path("docs").glob("*.pdf"):
        for n , page in enumerate(PdfReader(pdf).pages,start=1):
            for piece in split(page.extract_text() or ""):
                chuncks.append({"text": piece , "file": pdf.name , "page": n})
            if not chuncks : 
                raise SystemExit("no text found in pdfs")
        model = SentenceTransformer(MODEL)
        vectors = model.encode([c["text"] for c in chuncks], normalize_embeddings=True)
        np.save("vectors.npy" , vectors)
        Path("chunks.json").write_text(json.dumps(chuncks), encoding="utf-8")
        print("Saved", len(chuncks), "chunks")

if __name__ == "__main__":
    main()