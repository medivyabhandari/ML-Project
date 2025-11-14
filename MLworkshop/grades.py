def grades(score):
    score=float(input("Enter exam score"))
    if(score>=90):
        return 'A'
    elif(score>=80 and score<90):
        return 'B'
    elif(score>=70 and score<80):
        return 'c'
    elif(score>=60 and score<70):
        return 'd'
    else:
        return 'F'