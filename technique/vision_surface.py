import cv2
import numpy as np

# Charger l'image
image = cv2.imread("briques.jpg")
if image is None:
    print("Erreur : image introuvable.")
    exit()

# Prétraitement
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)

# Détection des contours
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

output = image.copy()
cv2.drawContours(output, contours, -1, (0, 255, 0), 2)

# 1) Choisir une brique "type" comme la plus grande boîte rectangulaire
areas = [(cv2.contourArea(c), c) for c in contours if cv2.contourArea(c) > 50]
areas.sort(key=lambda x: x[0], reverse=True)

if not areas:
    print("Aucune brique détectée.")
    exit()

_, ref_cnt = areas[0]
x, y, w_px, h_px = cv2.boundingRect(ref_cnt)

# 2) Définir dimensions réelles d'une brique (à adapter)
w_cm, h_cm = 20.0, 10.0  # ex: 20 cm x 10 cm

cm_per_px_w = w_cm / w_px
cm_per_px_h = h_cm / h_px
cm_per_px = (cm_per_px_w + cm_per_px_h) / 2.0  # moyenne simple

# 3) Calculer la surface totale
surface_totale_px2 = sum(cv2.contourArea(c) for c in contours)
surface_totale_cm2 = surface_totale_px2 * (cm_per_px ** 2)
surface_totale_m2 = surface_totale_cm2 / 10000.0

# Affichages
cv2.putText(output, f"Echelle: {cm_per_px:.4f} cm/px", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
cv2.putText(output, f"Surface: {surface_totale_m2:.3f} m^2", (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
cv2.rectangle(output, (x, y), (x+w_px, y+h_px), (255, 255, 0), 2)
cv2.putText(output, f"Ref: {w_px}x{h_px}px -> {w_cm}x{h_cm}cm", (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

cv2.imshow("Conversion pixel -> metres", output)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(f"Echelle approx: {cm_per_px:.5f} cm/px")
print(f"Surface totale: {surface_totale_m2:.4f} m^2")

