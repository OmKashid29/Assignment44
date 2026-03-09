import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

def main():
    Border = "-"*80
    #========================================================
    # Step 1 : Get Data
    #========================================================
    print(Border)
    print("Step 1 : Get Data")
    print(Border)

    df = pd.read_csv("Advertising.csv")
    print("Data loaded successfully")

    #========================================================
    # Step 2 : Clean,prepare and manipulate data
    #========================================================
    print(Border)
    print("Step 2 : Clean,prepare and manipulate data")
    print(Border)

    print("Shape before removing empty colunms : ",df.shape)
    if "Unnamed: 0" in df.columns:
        df.drop(columns="Unnamed: 0",inplace=True)

    print("Shape after removing empty colunms : ",df.shape)

    print(Border)

    df.dropna(inplace=True)
    print("Total records : ",df.shape[0])
    print("Total colunms : ",df.shape[1])
    print(Border)

    X = df[["TV","radio","newspaper"]]
    Y = df["sales"]

    print("Shape of independent variables : ",X.shape)
    print("Shape of dependent variables : ",Y.shape)

    #========================================================
    # Step 3 : Train Data
    #========================================================
    print(Border)
    print("Step 3 : Train Data")
    print(Border)

    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.5)
    
    print("X_train shape : ",X_train.shape)
    print("X_test shape : ",X_test.shape)
    print("Y_train shape : ",Y_train.shape)
    print("Y_test shape : ",Y_test.shape)

    model = LinearRegression()
    model.fit(X_train,Y_train)

    #========================================================
    # Step 4 : Test Data
    #========================================================
    print(Border)
    print("Step 4 : Test Data")
    print(Border)

    Y_Pred = model.predict(X_test)

    #========================================================
    # Step 5 : Display result
    #========================================================
    print(Border)
    print("Step 5 : Display result")
    print(Border)

    for x,y in zip(Y_test,Y_Pred):
        print(f"Actual value : {x} , Predicted value : {y}")

if __name__=="__main__":
    main()