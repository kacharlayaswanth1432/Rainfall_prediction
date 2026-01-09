import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

st.set_page_config(page_title="Rainfall prediction")
st.title("Rainfall Prediction")

states = {"Andhra_Pradesh","Tamil_Nadu","Karnataka","Maharastra","kerala","Rajasthan"}
months = {"Jan","Feb","March","April","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"}

data = []
for state in states:
   for month_index, month in enumerate(months):
      if month in ["Jun","Jul","Aug","Sep"]:
         rainfall = 150+month_index*5
         humidity = 75
         temp = 28
      else:
         rainfall = 20+month_index*2
         humidity = 45
         temp = 35  

      if state == "kerala":
         rainfall+=40 
      elif state == "Rajasthan":
         rainfall-=20
      wind_speed = 10+month_index
      data.append([state,month,temp,wind_speed,humidity,rainfall])
df = pd.DataFrame(data,columns=["state",'month','Avg_temperature','wind_speed','humidity','rainfall'])

if st.checkbox('Show Dataset'):
   st.write(df.head(10))
   st.write('Total Dataset',df.shape[0])
df_encoded = pd.get_dummies(df,drop_first=True)

# data spliting into train and test 
X = df_encoded.drop('rainfall',axis=1)
y= df_encoded['rainfall']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,shuffle=False)
# model training 
model = LinearRegression()
model.fit(X_train,y_train)
# model testing with unseen data 
y_pred = model.predict(X_test)

# model accuracy 
r2 = r2_score(y_test,y_pred)
print(f"accuracy:{r2}")

st.title("Enter climate details:")

state_input = st.selectbox("Select State:",states)
month_input = st.selectbox("Select Month:",months)
temperature = st.slider("Average temp(C):", 15, 45, 25)
humidity_input = st.slider("Humidity(%):", 15, 90, 50)
wind_speed_input = st.slider("Wind Speed(km/h):", 5, 40, 10)

input_data = pd.DataFrame([{
   'state':state_input,
   'month' :month_input,
   'temp':temperature,
   'humidity':humidity_input,
   'wind_speed':wind_speed_input
 }])


input_data_encoded = pd.get_dummies(input_data)
input_data_encoded = input_data_encoded.reindex(columns=X.columns,fill_value=0)

if st.button("Predict Rainfall"):
    predict = model.predict(input_data_encoded)[0]
    st.success(f"Prediction:{predict:.2f}mm")
   




