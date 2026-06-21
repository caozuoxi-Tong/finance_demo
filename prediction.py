import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 读取训练集（你本地可正常打开）
df = pd.read_csv(r"D:\python\user_balance_table.csv")
df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')

# 按日期聚合每日申购、赎回总额
daily_data = df.groupby('report_date').agg(
    total_purchase_amt=('total_purchase_amt', 'sum'),
    total_redeem_amt=('total_redeem_amt', 'sum')
).reset_index()

# 构造时序特征
def create_time_feature(data):
    data['year'] = data['report_date'].dt.year
    data['month'] = data['report_date'].dt.month
    data['day'] = data['report_date'].dt.day
    data['weekday'] = data['report_date'].dt.weekday
    data['lag1_purchase'] = data['total_purchase_amt'].shift(1)
    data['lag7_purchase'] = data['total_purchase_amt'].shift(7)
    data['lag1_redeem'] = data['total_redeem_amt'].shift(1)
    data['lag7_redeem'] = data['total_redeem_amt'].shift(7)
    data['roll7_purchase'] = data['total_purchase_amt'].rolling(window=7).mean()
    data['roll7_redeem'] = data['total_redeem_amt'].rolling(window=7).mean()
    return data

daily_data = create_time_feature(daily_data)
daily_data = daily_data.dropna()

feature_cols = [
    'year', 'month', 'day', 'weekday',
    'lag1_purchase', 'lag7_purchase', 'roll7_purchase',
    'lag1_redeem', 'lag7_redeem', 'roll7_redeem'
]
X = daily_data[feature_cols]
y_purchase = daily_data['total_purchase_amt']
y_redeem = daily_data['total_redeem_amt']

# 划分训练、验证集
X_train, X_val, y_train_p, y_val_p = train_test_split(X, y_purchase, test_size=0.2, shuffle=False)
_, _, y_train_r, y_val_r = train_test_split(X, y_redeem, test_size=0.2, shuffle=False)

# 训练随机森林
rf_p = RandomForestRegressor(n_estimators=100, random_state=42)
rf_p.fit(X_train, y_train_p)
rf_r = RandomForestRegressor(n_estimators=100, random_state=42)
rf_r.fit(X_train, y_train_r)

pred_rf_p = rf_p.predict(X_val)
pred_rf_r = rf_r.predict(X_val)
print("随机森林 申购MSE误差：", mean_squared_error(y_val_p, pred_rf_p))
print("随机森林 赎回MSE误差：", mean_squared_error(y_val_r, pred_rf_r))

# 构造2014-09-01 ~ 2014-09-30 标准30天日期
future_dates = pd.date_range(start='2014-09-01', end='2014-09-30', freq='D')
test_df = pd.DataFrame({'report_date': future_dates})

# 基础日期特征
test_df['year'] = test_df['report_date'].dt.year
test_df['month'] = test_df['report_date'].dt.month
test_df['day'] = test_df['report_date'].dt.day
test_df['weekday'] = test_df['report_date'].dt.weekday

# 填充滞后特征
last_data = daily_data.copy()
test_df['lag1_purchase'] = last_data['total_purchase_amt'].iloc[-1]
test_df['lag7_purchase'] = last_data['total_purchase_amt'].iloc[-7]
test_df['lag1_redeem'] = last_data['total_redeem_amt'].iloc[-1]
test_df['lag7_redeem'] = last_data['total_redeem_amt'].iloc[-7]

# 填充7日滚动均值特征
test_df['roll7_purchase'] = last_data['total_purchase_amt'].tail(7).mean()
test_df['roll7_redeem'] = last_data['total_redeem_amt'].tail(7).mean()

# 预测9月30天数据
test_features = test_df[feature_cols]
test_df['purchase'] = rf_p.predict(test_features)
test_df['redeem'] = rf_r.predict(test_features)

# 构造提交表格
sub = test_df[['report_date', 'purchase', 'redeem']].copy()

# 日期转为8位纯数字
sub['report_date'] = sub['report_date'].dt.strftime('%Y%m%d').astype(int)
# 金额非负取整
sub['purchase'] = sub['purchase'].clip(lower=0).round(0).astype(int)
sub['redeem'] = sub['redeem'].clip(lower=0).round(0).astype(int)

# 输出到桌面，彻底解决权限拒绝报错，无表头
sub.to_csv(r"C:\Users\18077\Desktop\tc_comp_predict_table.csv", index=False, header=False, encoding="utf-8")
print("✅ 文件生成到桌面：tc_comp_predict_table.csv")
print("校验规则：无表头、30行、日期20140901~20140930、金额为非负整数")
print("前5行预览：")
print(sub.head())