import cv2
import matplotlib.pyplot as plt
import pytesseract

russianplate1_original = cv2.imread('/Users/rubypham/Desktop/School/CSC515/Portfolio/russianlicenseplate1.jpg')
russianplate2_original = cv2.imread('/Users/rubypham/Desktop/School/CSC515/Portfolio/russianlicenseplate3.jpg')
nonrussianplate_original = cv2.imread('/Users/rubypham/Desktop/School/CSC515/Portfolio/nonrussianlicenseplate1.jpg')

#grayscale image
russianplate1_gray = cv2.cvtColor(russianplate1_original, cv2.COLOR_BGR2GRAY)
russianplate2_gray = cv2.cvtColor(russianplate2_original, cv2.COLOR_BGR2GRAY)
nonrussianplate_gray = cv2.cvtColor(nonrussianplate_original, cv2.COLOR_BGR2GRAY)

# pre-trained cascades classifier for russian license plate detetion detection
plates_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml')

plate1 = plates_cascade.detectMultiScale(russianplate1_gray, 1.3, 5)
plate2 = plates_cascade.detectMultiScale(russianplate2_gray, 1.3, 5)
plate3 = plates_cascade.detectMultiScale(nonrussianplate_gray, 1.3, 5)

# license plate detection
for (x, y, w, h) in plate1:
    cv2.rectangle(russianplate1_original, (x, y), (x+w, y+h), (0, 0, 255), 2)
    plate_region1 = russianplate1_gray[y:y+h, x:x+w]

for (x, y, w, h) in plate2:
    cv2.rectangle(russianplate2_original, (x, y), (x+w, y+h), (0, 0, 255), 2)
    plate_region2 = russianplate2_gray[y:y+h, x:x+w]

for (x, y, w, h) in plate3:
    cv2.rectangle(nonrussianplate_original, (x, y), (x+w, y+h), (0, 0, 255), 2)
    plate_region3 = nonrussianplate_gray[y:y+h, x:x+w]

#display
plt.figure(figsize=(12, 7))
plt.subplot(3, 3, 1), plt.imshow(cv2.cvtColor(russianplate1_original, cv2.COLOR_BGR2RGB)), plt.title('Vehicle with Russian Plate Detected 1')
plt.subplot(3, 3, 2), plt.imshow(cv2.cvtColor(russianplate2_original, cv2.COLOR_BGR2RGB)), plt.title('Vehicle with Russian Plate Detected 2')
plt.subplot(3, 3, 3), plt.imshow(cv2.cvtColor(nonrussianplate_original, cv2.COLOR_BGR2RGB)), plt.title('Non Russian Plate Vehicle')
plt.subplot(3, 3, 4), plt.imshow(cv2.cvtColor(plate_region1, cv2.COLOR_BGR2RGB)), plt.title('Extracted Russian License Plate 1')
plt.subplot(3, 3, 5), plt.imshow(cv2.cvtColor(plate_region2, cv2.COLOR_BGR2RGB)), plt.title('Extracted Russian License Plate 2')
plt.subplot(3, 3, 6), plt.imshow(cv2.cvtColor(plate_region3, cv2.COLOR_BGR2RGB)), plt.title('Adaptive Threshold Close Object')
plt.show()

