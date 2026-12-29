import pandas as pd

df = pd.read_csv('data/historical_lst.csv')

print("Historical LST CSV loaded successfully!")

print("\nDataset shape:", df.shape)

print("\nLST records:")
print(df)

print("\nRecords per year:")
print(df.groupby('Year').size())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate years:")
print(df.duplicated(['Year']).sum())

print("\nLST temperature range:")
print(
    df['Average_LST_Celsius'].min(),
    "to",
    df['Average_LST_Celsius'].max()
)

print("\nTotal records:", len(df))