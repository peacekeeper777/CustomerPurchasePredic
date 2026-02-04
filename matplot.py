import matplotlib.pyplot as plt
# x = [0,6,20,70]
# y = [0,10,40,100]
# plt.plot(x,y)
# plt.title("amplitude vs time")
# plt.ylabel('amplitude')
# plt.xlabel('time')
# plt.show()
# x = [10,20,30,40]
# y = ["A","B","C","D"]
# plt.bar(y,x,color = 'green')
# plt.show()
grades = 'A', 'A-', 'B', 'B-', 'C', 'E'

gradeCount = [50, 60, 140, 160, 30, 20]
plt.pie(gradeCount,labels = grades,autopct="%1.1f%%")
plt.show()