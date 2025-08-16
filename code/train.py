import stackmodel
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

path = 'D:/美团大赛/选题六/data/user_behavior_nonan_cc_2.csv'
data = pd.read_csv(path)
data_train = data.copy()

Coupons = data_train['Coupons'].values # 获取所有的优惠券
CouponAmt = data_train['Coupon_amt'].values
PriceLimit = data_train['Coupon_price_limit'].values
OrderInfo = data_train['TotalPay'].values
Orders = data_train['Orders'].values
#---------------------------------------------------------------------------------------------------------------------------------

# 将数据转化为列表
import ast
Coupons = [ast.literal_eval(coupon) for coupon in Coupons]
CouponAmt = [ast.literal_eval(i) for i in CouponAmt]
PriceLimit = [ast.literal_eval(order) for order in PriceLimit]
OrderInfo = [ast.literal_eval(order) for order in OrderInfo]
Orders = [ast.literal_eval(order) for order in Orders]

# 由于coupon是种类，故将其转换为int
for i in range(len(Coupons)):
    Coupons[i] = [int(Coupon) for Coupon in Coupons[i]]

for i in range(len(PriceLimit)):
    PriceLimit[i] = [x + 1 if x == 0 else x for x in PriceLimit[i]]

ResPay = []
for i in range(len(Orders)):
    temp = []
    totl = OrderInfo[i]
    ords = Orders[i]

    for j in range(len(totl)):
        temp.append(totl[j] - ords[j])
    
    ResPay.append(temp)
    
#------------------------------------------------------------------------------------------------------------------------------
# 剔除掉订单行为小于3次的用户
for i in range(len(Coupons)):
    if len(Coupons[i]) < 3:
        Coupons[i] = []
        CouponAmt[i] = []
        PriceLimit[i] = []
        OrderInfo[i] = []
        ResPay[i] = []

#---------------------------------------------------------------------------------------------------------------------------------
# 训练集测试集构造
train_coupons = []
train_coupon_amt = []
train_price_limit = []
train_order_infor = []
train_res_pay = []
train_target = []

test_coupons = []
test_coupon_amt = []
test_price_limit = []
test_order_infor = []
test_res_pay = []
test_target = []

for i in range(len(Coupons)):
    n = len(Coupons[i])
    
    if n < 3:
        continue

    
    coupons_temp = Coupons[i]
    coupon_amt_temp = CouponAmt[i]
    price_limit_temp = PriceLimit[i]
    order_infot_temp = OrderInfo[i]
    res_pay_temp = ResPay[i]

    train_c_temp = []
    train_ca_temp = []
    train_pl_temp = []
    train_od_temp = []
    train_rp_temp = []
    train_t = []
    
    test_c_temp = []
    test_ca_temp = []
    test_pl_temp = []
    test_od_temp = []
    test_rp_temp = []
    test_t = []

    for j in range(2,n-3):
        train_c_temp.append(coupons_temp[0:j])
        train_ca_temp.append(coupon_amt_temp[0:j])
        train_pl_temp.append(price_limit_temp[0:j])
        train_od_temp.append(order_infot_temp[0:j])
        train_rp_temp.append(res_pay_temp[0:j])
        train_t.append(coupons_temp[j])

    for j in range(n-3,n):
        test_c_temp.append(coupons_temp[0:j])
        test_ca_temp.append(coupon_amt_temp[0:j])
        test_pl_temp.append(price_limit_temp[0:j])
        test_od_temp.append(order_infot_temp[0:j])
        test_rp_temp.append(res_pay_temp[0:j])
        test_t.append(coupons_temp[j])

    train_coupons += train_c_temp
    train_coupon_amt += train_ca_temp
    train_price_limit += train_pl_temp
    train_order_infor += train_od_temp
    train_res_pay += train_rp_temp
    train_target += train_t

    test_coupons += test_c_temp
    test_coupon_amt += test_ca_temp
    test_price_limit += test_pl_temp
    test_order_infor += test_od_temp
    test_res_pay += test_rp_temp
    test_target += test_t

train_loader = DataLoader(
    stackmodel.StackData(
                dataTotalPay = train_order_infor, 
                dataResPay = train_res_pay, 
                coupons = train_coupons, 
                labels = train_target,
                max_len = 10
            ),
    batch_size=1024,
    shuffle=True
)

print('数据准备完毕')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = stackmodel.StackResOrderModel(
                num_coupons = 17,
                embedding_size_gru=32, # embedding层的维数
                gru_hidden_size = 64, # gru层维数
                gru_num_layers = 3, # gru层
                drop_rate = 0.2, # dropout比例
                embed_dim_sas = 64,  # 嵌入维度（券的嵌入维度）
                max_len = 10, # 序列长度（历史序列长度）
                num_heads = 2, # 注意力头数
                num_layers = 2, # Transformer 层数
                dropout = 0.2).to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)

loss_fn = nn.CrossEntropyLoss()

loss_history = []

epochs = 150

print('模型搭建完毕')

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for (dataTotalPay,dataResPay,coupons,order_infor,attention_mask),train_target in train_loader:
        
        dataTotalPay = dataTotalPay.to(device)
        dataResPay = dataResPay.to(device)
        coupons = coupons.to(device)
        order_infor = order_infor.to(device)
        attention_mask = attention_mask.to(device)
        train_target = train_target.to(device)

        optimizer.zero_grad()
        output = model(
            dataTotalPay = dataTotalPay, 
            dataResPay = dataResPay,
            coupons = coupons,
            order_pay = order_infor,
            attention_mask = attention_mask
        )  # shape: (batch_size, num_classes)
        
        loss = loss_fn(output, train_target)  # shape: (batch_size,)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f'Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader):.4f}')
    loss_history.append(total_loss / len(train_loader))


# 保存loss
pd.DataFrame({'loss': loss_history}).to_csv('loss_history.csv', index=False)

#计算精确度
correct, total = 0, 0
with torch.no_grad():
    for (dataTotalPay,dataResPay,coupons,order_infor,attention_mask),train_target in train_loader:
        dataTotalPay = dataTotalPay.to(device)
        dataResPay = dataResPay.to(device)
        coupons = coupons.to(device)
        order_infor = order_infor.to(device)
        attention_mask = attention_mask.to(device)
        train_target = train_target.to(device)
        
        output = model(
            dataTotalPay = dataTotalPay, 
            dataResPay = dataResPay,
            coupons = coupons,
            order_pay = order_infor,
            attention_mask = attention_mask
        )
        
        _, predicted = torch.max(output, 1)
        total += train_target.size(0)
        correct += (predicted == train_target).sum().item()

accuracy = 100 * correct / total
print(f"训练集准确率：{accuracy:.2f}%")



test_loader = DataLoader(
    stackmodel.StackData(
                dataTotalPay = test_order_infor, 
                dataResPay = test_res_pay, 
                coupons = test_coupons, 
                labels = test_target,
                max_len = 10
            ),
    batch_size=1024,
    shuffle=True
)
model.eval()

# 用来存储所有预测的结果
all_preds = []
all_labels = []

# 禁用梯度计算，以提高计算效率
with torch.no_grad():
    # 遍历测试集
    for (dataTotalPay,dataResPay,coupons,order_infor,attention_mask),train_target in train_loader:
        dataTotalPay = dataTotalPay.to(device)
        dataResPay = dataResPay.to(device)
        coupons = coupons.to(device)
        order_infor = order_infor.to(device)
        attention_mask = attention_mask.to(device)
        train_target = train_target.to(device)
        
        preds = model(
            dataTotalPay = dataTotalPay, 
            dataResPay = dataResPay,
            coupons = coupons,
            order_pay = order_infor,
            attention_mask = attention_mask
        )

        # 保存预测值
        all_preds.append(preds)

        # 保存真实标签
        all_labels.append(train_target)

# 将预测结果和真实标签连接起来
all_preds = torch.cat(all_preds, dim=0)
all_labels = torch.cat(all_labels, dim=0)

# 计算损失
loss = loss_fn(all_preds, all_labels)

print(loss)