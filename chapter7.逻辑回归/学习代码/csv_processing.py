import pandas as pd

# 设置pandas在打印对象时显示所有列
pd.set_option("display.max_columns",None)

# 从csv文件中读取数据
df = pd.read_csv(r"D:\Course\rethinkFun\chapter7.逻辑回归\titanic\train.csv")

# 删除无关特征
df = df.drop(columns=["PassengerId","Name","Ticket"])

# 删除有缺省值的样本
df = df.dropna(subset=["Age"])

# 对样本离散值进行独热编码
df = pd.get_dummies(df,columns=["Sex","Embarked"],dtype=int) # 不加dtype会默认转为true/false的独热编码

print(df.columns)