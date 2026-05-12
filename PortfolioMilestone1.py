import cv2 #open cv 

#import the image
brain_image = cv2.imread("/Users/rubypham/Desktop/School/CSC515/Portfolio/shutterstock93075775--250.jpg")

#display
cv2.imshow("Brain image", brain_image)

#save a copy
out_dir = "/Users/rubypham/Desktop/School/CSC515"
cv2.imwrite("/Users/rubypham/Desktop/School/CSC515/imagecopy.jpg", brain_image)
