"""Create public/synthetic resource baselines; never opens personal papers."""
import io
import json
from pathlib import Path
from pypdf import PdfReader
from PIL import Image, ImageDraw, ImageFont
from sentence_transformers import SentenceTransformer
from fetch_fixture import ensure_fixture

HERE = Path(__file__).resolve().parent
TEXTS = ['The Transformer uses attention instead of recurrent layers.', 'Adam adapts the learning rate using first and second moments.', 'This study uses a customer churn dataset.', 'The authors report limitations and future research.', 'What architecture does the paper propose?']
pdf = PdfReader(ensure_fixture())
pages = []
for number, page in enumerate(pdf.pages, 1):
    text = page.extract_text() or ''
    lines = [' '.join(line.split()) for line in text.splitlines() if len(line.split()) >= 7 and all(ord(c)<128 for c in line)]
    probe = lines[len(lines)//2] if lines else ' '.join(text.split()[:10])
    pages.append({'page': number, 'probe': probe})
expected = 'Scanned document test. The model achieved 91 percent accuracy.'
image = Image.new('RGB', (1600, 500), 'white')
draw = ImageDraw.Draw(image)
font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 42)
draw.text((60, 130), 'Scanned document test.', fill='black', font=font)
draw.text((60, 220), 'The model achieved 91 percent accuracy.', fill='black', font=font)
image.save(HERE / 'scanned-fixture.pdf', 'PDF', resolution=150)
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
vectors = model.encode(TEXTS, normalize_embeddings=True).tolist()
result = {'pdfPages': pages, 'embeddings': {'texts': TEXTS, 'vectors': vectors}, 'ocr': {'expected': expected}, 'fixtures': {'reading': 'arXiv:1706.03762 (public paper)', 'scan': 'Synthetic OCR fixture, not a research result'}}
(HERE / 'resource-native.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'Baseline: {len(pages)} PDF pages, {len(vectors)} vectors x {len(vectors[0])} dimensions; synthetic scanned PDF generated')
