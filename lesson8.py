import cv2, sys, numpy, os

haar_file='haarcascade_frontalface_default.xml'
sub_data='fahmida'
path=os.path.join('datasets', sub_data)
# os.mkdir(path)

(width,height)=(450,450)
face_casade=cv2.CascadeClassifier(haar_file)
webcam=cv2.VideoCapture(0)

count=1
while count <30:
    (_,img)=webcam.read()
    print(img.size)
    grey=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces=face_casade.detectMultiScale(grey,1.3,4)
    for(x,y,w,h) in faces:
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,0),2)
        face=grey[y:y+h,x:x+w]
        face_resize=cv2.resize(face,(width,height))
        cv2.imwrite('%s/%s.png'% (path,count),face_resize)

    count=count+1
    
