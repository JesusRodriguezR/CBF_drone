"""Generate the printable 100 mm ArUco marker used by the camera prototype."""

import os
import cv2
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..", "pimiento_marker_0.png"))
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
if hasattr(cv2.aruco, "generateImageMarker"):
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 900)
else:
    marker = cv2.aruco.drawMarker(dictionary, 0, 900)
cv2.imwrite(OUT, marker)
image = Image.fromarray(marker)
image.save(OUT, dpi=(152.4, 152.4))
pdf_path = os.path.splitext(OUT)[0] + ".pdf"
page = canvas.Canvas(pdf_path, pagesize=letter, pageCompression=1)
page.setTitle("100 mm Pimiento AR Marker — Letter")
page.setAuthor("Pimiento AR prototype")
page.drawImage(ImageReader(image), (letter[0] - 50 * mm) / 2, (letter[1] - 50 * mm) / 2,
               width=50 * mm, height=50 * mm, preserveAspectRatio=True, mask="auto")
page.setFont("Helvetica", 10)
page.drawCentredString(letter[0] / 2, (letter[1] - 50 * mm) / 2 - 18,
                       "100 mm marker — print at Actual Size / 100%")
page.save()
print("Wrote", OUT, "and", pdf_path, "(US Letter page; marker is exactly 100 mm square)")
