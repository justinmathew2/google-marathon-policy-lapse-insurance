import pandas as pd
import random
from datetime import timedelta
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load dataset
df = pd.read_csv('home_insurance.csv')

# 2. Data cleaning and missing value handling
missing_value_threshold = 0.7
missing_value_percentages = df.isnull().sum() / len(df)

columns_to_drop = missing_value_percentages[missing_value_percentages > missing_value_threshold].index
df.drop(columns=columns_to_drop, inplace=True)

df.dropna(subset=['POL_STATUS'], inplace=True)

# Drop rows with missing PAYMENT_FREQUENCY
df.dropna(subset=['PAYMENT_FREQUENCY'], inplace=True)

# Fill missing values in RISK_RATED_AREA_B and RISK_RATED_AREA_C
df['RISK_RATED_AREA_B']=df['RISK_RATED_AREA_B'].fillna(df['RISK_RATED_AREA_B'].mode().iloc[0])
df['RISK_RATED_AREA_C']=df['RISK_RATED_AREA_C'].fillna(df['RISK_RATED_AREA_C'].mode().iloc[0])

df['POL_STATUS']=df['POL_STATUS'].str.lower()
df=df[df['POL_STATUS']!='unknown']

# 3. Convert target to binary: 0 = live, 1 = lapsed or cancelled
df['POL_STATUS'] = df['POL_STATUS'].apply(lambda x: 1 if x in ['lapsed', 'cancelled'] else 0)

# 4. Feature Engineering
df['COVER_START'] = pd.to_datetime(df['COVER_START'],format='%d/%m/%Y', errors='coerce')
df['QUOTE_DATE'] = pd.to_datetime(df['QUOTE_DATE'], format='%m/%d/%Y', errors='coerce')
df['P1_DOB'] = pd.to_datetime(df['P1_DOB'], format='%d/%m/%Y', errors='coerce')

def generate_random_quote(cover_start):
	if pd.isnull(cover_start):
		return pd.NaT
	days_before=random.randint(1,30)
	return cover_start - timedelta(days=days_before)

df['QUOTE_DATE']=df.apply(lambda row: generate_random_quote(row['COVER_START']) if pd.isnull(row['QUOTE_DATE'])else row['QUOTE_DATE'], axis=1)

df['QUOTE_YEAR'] = df['QUOTE_DATE'].dt.year
df['QUOTE_MONTH'] = df['QUOTE_DATE'].dt.month
df['COVER_GAP_DAYS'] = (df['COVER_START'] - df['QUOTE_DATE']).dt.days
df['AGE'] = (pd.to_datetime('today') - df['P1_DOB']).dt.days // 365

df=df.drop(columns=['QUOTE_DATE', 'COVER_START', 'P1_DOB'])

# 5. Encode categorical features
label_encoders = {}
categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# 6. Prepare features and target
X = df.drop(columns=['POL_STATUS'])
y = df['POL_STATUS']

# 7. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 8. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)

# 9. Train Random Forest classifier
rf_clf = RandomForestClassifier(random_state=42)
rf_clf.fit(X_train_scaled, y_train)

# 10. Save model and preprocessing objects
joblib.dump(rf_clf, 'lapse_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
joblib.dump(label_encoders, 'label_encoders.joblib')

# 11. Optional: Evaluate accuracy
y_pred = rf_clf.predict(X_test_scaled)
from sklearn.metrics import accuracy_score
print(f"Accuracy Score: {accuracy_score(y_test, y_pred)}")
