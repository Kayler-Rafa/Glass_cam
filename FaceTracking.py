import cv2
import numpy as np

# Carrega o classificador Haar Cascade para detecção de rostos
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("Erro ao carregar o classificador")

# Carrega a imagem do filtro (óculos)
filter_img = cv2.imread("glass.png", cv2.IMREAD_UNCHANGED)

# Inicia captura da webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Converte para escala de cinza
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detecta rostos
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30,30)
    )

    # Para cada rosto detectado
    for (x, y, w, h) in faces:

        # Desenha retângulo ao redor da face
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        # Escreve texto na tela
        cv2.putText(frame,
                    "Rosto Detectado",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,0),
                    2)

        # -------------------------------
        # APLICANDO FILTRO DE OCULOS
        # -------------------------------

        # Redimensiona o filtro para o tamanho do rosto
        filter_width = w
        filter_height = int(filter_width * filter_img.shape[0] / filter_img.shape[1])

        resized_filter = cv2.resize(filter_img, (filter_width, filter_height))

        # Posição onde o filtro será aplicado
        y1 = y + int(h*0.25)
        y2 = y1 + filter_height
        x1 = x
        x2 = x + filter_width

        # Verificação de limites da tela
        if y2 > frame.shape[0]:
            y2 = frame.shape[0]

        if x2 > frame.shape[1]:
            x2 = frame.shape[1]

        # Se a imagem tiver canal alpha (transparência)
        if resized_filter.shape[2] == 4:

            alpha = resized_filter[:,:,3] / 255.0
            rgb_filter = resized_filter[:,:,:3]

            for c in range(3):
                frame[y1:y2, x1:x2, c] = (
                    alpha[0:y2-y1,0:x2-x1] * rgb_filter[0:y2-y1,0:x2-x1,c] +
                    (1-alpha[0:y2-y1,0:x2-x1]) * frame[y1:y2, x1:x2, c]
                )

    # Mostra o vídeo
    cv2.imshow("Filtro de Rosto", frame)

    # Tecla ESC para sair
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()