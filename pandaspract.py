import pandas as pd
# x = {'Name': ['Rose','John', 'Jane', 'Mary'],
#      'ID': [1, 2, 3, 4],
#      'Department': ['Architect Group', 'Software Group', 'Design Team', 'Infrastructure'], 
#       'Salary':[100000, 80000, 50000, 60000]}
# print(pd.DataFrame(x))
# print(pd.DataFrame(x)['ID']) #to retrieve column name
# print(type(pd.DataFrame(x)['ID']))
# print(type(pd.DataFrame(x)))
# print(pd.DataFrame(x)[['Department','Salary','ID']])
a = {'Student':['David', 'Samuel', 'Terry', 'Evan'],

      'Age':['27', '24', '22', '32'],
      'Country':['UK', 'Canada', 'China', 'USA'],
      'Course':['Python','Data Structures','Machine Learning','Web Development'],
      'Marks':['85','72','89','76']}
# b = pd.DataFrame(a)['Marks']
# print(b)
# c = pd.DataFrame(a)[['Country','Course']]
# print(c)
df = pd.DataFrame(a)
df1 = df[df['Marks']<'80']
print(df[df['Marks']<'80'])
df1.to_csv()