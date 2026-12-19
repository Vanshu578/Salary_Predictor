import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import streamlit as st

#Loading the dataset
dataset=pd.read_csv("C:/Users/User/Desktop/Data Science/Salary Prediction/Salary Data.csv")
he=dataset.head(2)

#---------------------------------------------------Data Preprocessing-------------------------------------------------#
#Checking the null
nl=dataset.isnull().sum()

#checking the dtypes
dt=dataset.dtypes

#droping the nulls 
dataset=dataset.dropna()
nl=dataset.isnull().sum()

#corrcting the dtypes of dataset
dataset['Age']=dataset['Age'].astype("int64")
dataset['Salary']=dataset['Salary'].astype("int64")
dt=dataset.dtypes

#Checking the duplicates 
dp=dataset.duplicated().sum()
dataset=dataset.drop_duplicates()
dp=dataset.duplicated().sum()
dataset=dataset.reset_index(drop=True)

#checking the data decription
dc=dataset.describe()

#shape
sh=dataset.shape
#(324, 6)

#cor=dataset.corr(numeric_only=True)
#plt.figure(figsize=(4,3))
#sns.heatmap(cor,annot=True,cmap='coolwarm',fmt=".2f")
#plt.show()

#removing the outliers 
#sns.boxplot(x='Salary',data=dataset)
#----------------------------------------------------------------------------------------------------------------------#

#---------------------------------------------------------Data Encoding------------------------------------------------#
#1) One -Hot Encoding
data=dataset[["Gender"]]
from sklearn.preprocessing import OneHotEncoder
ohe=OneHotEncoder(drop='first')
ar=ohe.fit_transform(data)
df=pd.DataFrame(ar.toarray(),columns=ohe.get_feature_names_out(['Gender']))

#Inserting it in original dataset
dataset=pd.concat([dataset,df],axis=1)

#2) Label Encoding
from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
le.fit(dataset["Education Level"])
le.transform(dataset["Education Level"])
dataset["Education Level"]=le.transform(dataset["Education Level"])

#3) Column Tranformer
from sklearn.compose import ColumnTransformer
def simplify_job_title(title: str) -> str:
    t = str(title).lower()
    if any(k in t for k in ["ceo", "chief", "vp", "vice president", "director"]):
        return "Executive/Director"
    if any(k in t for k in ["senior", "sr", "lead", "principal", "manager"]):
        return "Senior/Manager"
    if any(k in t for k in ["junior", "jr", "entry", "trainee", "intern", "associate"]):
        return "Junior/Entry"
    return "Mid"

dataset["Job_Level"] = dataset["Job Title"].apply(simplify_job_title)

#Encoding the  New Column
data=dataset[["Job_Level"]]
ohe1=OneHotEncoder(drop='first')
ar1=ohe1.fit_transform(data)
df1=pd.DataFrame(ar1.toarray(),columns=ohe1.get_feature_names_out(['Job_Level']))

#Inserting it in original dataset
dataset=pd.concat([dataset,df1],axis=1)
#----------------------------------------------------------------------------------------------------------------------#

#-------------------------------------------Feature Selection And Split------------------------------------------------#
x = dataset.drop(columns=["Salary", "Job Title", "Job_Level","Gender"])
y=dataset["Salary"]

#Train and Test Split
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.8,test_size=0.2,random_state=42)

#Performing The Scalling
from sklearn.preprocessing import StandardScaler
ss=StandardScaler()
x_train_scaled=ss.fit_transform(x_train)
x_test_scaled=ss.transform(x_test)
#----------------------------------------------------------------------------------------------------------------------#

#----------------------------------------------------Model Training----------------------------------------------------#
#1) Linear Regression
from sklearn.linear_model import LinearRegression

#Making the Model
lr=LinearRegression()
lr.fit(x_train_scaled,y_train)

#Checking the Accuracy
score_lr=lr.score(x_test_scaled,y_test)*100,lr.score(x_train_scaled,y_train)*100
#(90.93390390402945, 93.25746314962548)

#Cross validation
from sklearn.model_selection import cross_val_score

#checking the accuracy
crossvs=cross_val_score(LinearRegression(),x_train_scaled,y_train,cv=5)
crossvs.sort()
#[0.8895826  0.92450021 0.93356328 0.94154366 0.94872575]

#Metrix calculation
from sklearn.metrics import mean_absolute_error,mean_squared_error
mae=mean_absolute_error(y_test,lr.predict(x_test_scaled))
#9562.677011110829
mse=mean_squared_error(y_test,lr.predict(x_test_scaled))
#171329903.81979266
rmse=np.sqrt(mean_squared_error(y_test,lr.predict(x_test_scaled)))
#13089.304940285892

#making the linear regression graph
#cs=pd.Series(lr.coef_,index=x.columns).sort_values()
#cs.plot(kind="barh",color="blue")
#plt.title("Linear Regression")
#plt.xlabel("Cofecient")
#plt.ylabel("features")

#2) Decission Tree Regression
from sklearn.tree import DecisionTreeRegressor

#Making the Model
dtr=DecisionTreeRegressor(max_depth=5,max_features=None,min_samples_leaf=2,min_samples_split=5,splitter='random')
dtr.fit(x_train_scaled,y_train)

#Checking the Score
score_dtr=dtr.score(x_test_scaled,y_test)*100,dtr.score(x_train_scaled,y_train)*100
#(88.39289898515634, 93.79065296775289)

#Hyperperameter tunning
from sklearn.model_selection import GridSearchCV

#Making the Parameters
pr={"splitter": ["best", "random"],
    "max_depth": [3, 4, 5, 6, 8, None],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": [None, "sqrt", 0.8]}

#Making the Model abd fit
gd=GridSearchCV(DecisionTreeRegressor(),param_grid=pr)
gd.fit(x_train_scaled,y_train)

#Seeing the best param
best_param=gd.best_params_
#{'max_depth': 5, 'max_features': None, 'min_samples_leaf': 2, 'min_samples_split': 5, 'splitter': 'random'}

#Cross validation
crossdtr=cross_val_score(DecisionTreeRegressor(),x_train_scaled,y_train,cv=5)
crossdtr.sort()
#[0.80728616 0.82258618 0.85528709 0.8771891  0.89866242]

#Graph for DTR
#from sklearn.tree import plot_tree
#plt.figure(figsize=(20,10))
#plot_tree(dtr)

#Metrix
from sklearn.metrics import r2_score
mse1=mean_squared_error(y_test,dtr.predict(x_test_scaled))
#254384610.9923593
mae1=mean_absolute_error(y_test,dtr.predict(x_test_scaled))
#12239.151828890426
rmse1=np.sqrt(mean_squared_error(y_test,dtr.predict(x_test_scaled)))
#15949.43920620281
rscore=r2_score(y_test,dtr.predict(x_test_scaled))
#0.8653897961082971"""

#3) Random Forest Regression
from sklearn.ensemble import RandomForestRegressor

#Making the Model and fit 
rf=RandomForestRegressor(max_depth=8,max_features='sqrt',min_samples_leaf=1,min_samples_split=5,n_estimators=200)
rf.fit(x_train_scaled,y_train)

#Checking the accuracy
score_rf=rf.score(x_test_scaled,y_test)*100,rf.score(x_train_scaled,y_train)*100
#(91.05636591496726, 96.79227531092597)

#Hyperperameter Tunning
pr1={"n_estimators": [100, 200, 300],
    "max_depth": [4, 6, 8, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 1.0],}

#Making the Model abd fit
#Hyperperameter tunning
from sklearn.model_selection import GridSearchCV

#Making the Model and fit
gd1=GridSearchCV(RandomForestRegressor(),param_grid=pr1)
gd1.fit(x_train_scaled,y_train)

#Best Param for 
rf_param=gd1.best_params_
#'max_depth': 8, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 5, 'n_estimators': 200}

#Cross validation
crossrf=cross_val_score(RandomForestRegressor(),x,y,cv=5)
crossrf.sort()
#[0.77056209 0.85949831 0.92623362 0.94103388 0.94200368]

#metrix
mse2=mean_squared_error(y_test,rf.predict(x_test_scaled))
#162771483.6493419
mae2=mean_absolute_error(y_test,rf.predict(x_test_scaled))
#8811.46680960708
rmse2=np.sqrt(mean_squared_error(y_test,rf.predict(x_test_scaled)))
#12758.192804991697
rscore2=r2_score(y_test,rf.predict(x_test_scaled))
#0.9138678141090422

#Get feature importances from the tuned Random Forest
importances = pd.Series(
    gd1.best_estimator_.feature_importances_,
    index=x.columns
).sort_values()

#plt.figure(figsize=(10, 6))
#importances.plot(kind="barh", color="blue")
#plt.title("Random Forest - Feature Importance")
#plt.xlabel("Importance Score")
#plt.ylabel("Features")
#plt.tight_layout()

#4)SVM(Support Vector Machine)
from sklearn.svm import SVR

#Making the Model and fit
sv=SVR(kernel="linear", C=10000)
sv.fit(x_train_scaled,y_train)

#checking the accuracy
score_sv=sv.score(x_test_scaled,y_test)*100,sv.score(x_train_scaled,y_train)*100
#(89.93114734228527, 92.99979794307606)

#joblib Task
final_model = gd1.best_estimator_

joblib.dump(ss, "scaler.pkl")
joblib.dump(final_model, "salary_model.pkl")
joblib.dump(list(x.columns), "feature_columns.pkl")
print("Saved scaler.pkl, salary_model.pkl, and feature_columns.pkl!")