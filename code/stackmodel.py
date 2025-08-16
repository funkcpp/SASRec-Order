import pandas as pd
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader

class TotalPay(nn.Module):
    def __init__(self,
                 num_coupons = 17, # coupons的种类
                 embedding_size=32, # embedding层的维数
                 gru_hidden_size=64, # gru层的扩充维数
                 gru_num_layers=3, # 
                 drop_rate = 0.2): #这里的data是指当时时刻用户的历史订单数据，num_coupons是指派发给用户的优惠券数量
        super(TotalPay, self).__init__()
    


        # 用MLP来做embedding
        self.embedding = nn.Sequential(
            nn.Linear(1, 512), # 1 -> 128
            nn.ReLU(),
            nn.Linear(512, 256), # 128 -> 64
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(256, 128), # 64 -> 32
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, embedding_size), # 64 -> 32
            nn.ReLU()
        ) 

        # 增加正则层
        self.bn = nn.BatchNorm1d(embedding_size)

        # 用GRU来做序列建模
        self.gru = nn.GRU(input_size = embedding_size, 
                          hidden_size = gru_hidden_size, 
                          num_layers = gru_num_layers, 
                          batch_first=True, 
                          bidirectional=False) # 输入：64  输出：64

        self.output = nn.Sequential(
            nn.BatchNorm1d(64),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(64, num_coupons),
            # 注意：最后不加 Softmax，交给 CrossEntropyLoss
        )
    
    def forward(self,data):

        embedding = self.embedding
        gru = self.gru
        output = self.output

        data = data.unsqueeze(-1) # [batch_size,10] -> [batch_size,10,1] 

        # 先做embedding
        embedding_data = embedding(data) 

        #再将embedding_data经过一个batchnorm
       
        embedding_data = embedding_data.transpose(1, 2)  # [batch, embed, seq]
        embedding_data = self.bn(embedding_data)
        embedding_data = embedding_data.transpose(1, 2)         # batch norm on feature dim
        
        # 然后做GRU
        gru_output, _ = gru(embedding_data)

        # 取最后一个时间步的输出作为输出
        output_data = output(gru_output[:, -1, :]) # [batch_size,1]

        return output_data


class ResPay(nn.Module):
    def __init__(self,
                num_coupons = 17, # coupons的种类
                embedding_size=32, # embedding层的维数
                gru_hidden_size=64, # gru层的扩充维数
                gru_num_layers=3, # 
                drop_rate = 0.2): #这里的data是指当时时刻用户的历史订单数据，num_coupons是指派发给用户的优惠券数量
        
        super(ResPay, self).__init__()


        # 用MLP来做embedding
        self.embedding = nn.Sequential(
            nn.Linear(1, 256), # 1 -> 128
            nn.ReLU(),
            nn.Linear(256, 128), # 64 -> 32
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, embedding_size), # 64 -> 32
            nn.ReLU()
        ) # [batch_size,30,32]
               
         # 增加正则层
        self.bn = nn.BatchNorm1d(embedding_size)
        
        # 用GRU来做序列建模
        self.gru = nn.GRU(input_size=embedding_size, 
                          hidden_size=gru_hidden_size, 
                          num_layers=gru_num_layers, 
                          batch_first=True, 
                          bidirectional=False) # 输入：64  输出：64

        self.output = nn.Sequential(
            nn.BatchNorm1d(64),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(64, num_coupons),
            # 注意：最后不加 Softmax，交给 CrossEntropyLoss
        )
    
    def forward(self,data):

        embedding = self.embedding
        gru = self.gru
        output = self.output

        data = data.unsqueeze(-1) # [batch_size,30] -> [batch_size,30,1] 

        # 先做embedding
        embedding_data = embedding(data) # [batch_size,30,32]

        #再将embedding_data经过一个batchnorm
        
        embedding_data = embedding_data.transpose(1, 2)  # [batch, embed, seq]
        embedding_data = self.bn(embedding_data)
        embedding_data = embedding_data.transpose(1, 2)         # batch norm on feature dim


        # 然后做GRU
        gru_output, _ = gru(embedding_data) # [batch_size,30,32]

        # 取最后一个时间步的输出作为输出
        output_data = output(gru_output[:, -1, :]) # [batch_size,1]

        return output_data


class StackResTotalPay(nn.Module):
    def __init__(self,
                num_coupons = 17, # coupons的种类
                embedding_size=32, # embedding层的维数
                gru_hidden_size=64, # gru层的扩充维数
                gru_num_layers=3, # 
                drop_rate = 0.2
                 ): 
        super(StackResTotalPay, self).__init__()

        self.num_coupons = num_coupons
        
        #TotalPay模型
        self.totalpay = TotalPay(
            num_coupons = num_coupons,
            embedding_size = embedding_size,
            gru_hidden_size = gru_hidden_size,
            gru_num_layers = gru_num_layers,
            drop_rate = drop_rate 
            )

        #ResPay模型
        self.respay = ResPay(
            num_coupons = num_coupons,
            embedding_size = embedding_size,
            gru_hidden_size = gru_hidden_size,
            gru_num_layers = gru_num_layers,
            drop_rate = drop_rate
            )

        # 加一个正则层
        self.bn = nn.BatchNorm1d(2 * num_coupons)

        # 最后的线性层
        self.fc = nn.Sequential(
            nn.Linear(2 * num_coupons, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_coupons),
        )

    def forward(self,dataTotalPay,dataResPay):
        # 先做TotalPay模型
        totalpay_output = self.totalpay(dataTotalPay)

        # 然后做ResPay模型
        respay_output = self.respay(dataResPay)

        # 将两个模型的输出拼接在一起
        output = torch.cat((totalpay_output, respay_output), dim=1)

        # 正则化
        
        output = self.bn(output)          # batch norm on feature dim

        # 经过一个线性层
        output = self.fc(output)

        return output
    

'''
这个代码是SASRec模型的实现,和基准模型不同的是在这里我们会暴露给SASRec用户订单成交价用来学习用户消费行为从而提升准确度
'''
class SASRec(nn.Module):
    def __init__(self, 
                 num_coupons = 17, # 商品数量（券的数量）  
                 embed_dim=64,  # 嵌入维度（券的嵌入维度）
                 max_len=10,  # 序列长度（历史序列长度）
                 num_heads=2,  # 注意力头数
                 num_layers=2,  # Transformer 层数
                 dropout=0.2,  # Dropout 比例
                ):
        
        super(SASRec, self).__init__()

        self.num_coupons = num_coupons
        self.embed_dim = embed_dim
        self.max_len = max_len

        # 嵌入层：商品嵌入 + 位置嵌入
        self.item_embedding = nn.Embedding(num_coupons + 1, embed_dim, padding_idx=0)

        self.embeddingOrder = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, embed_dim)
        )


        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        
        # Transformer Block
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出分类（多分类）
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_coupons)
        )

    
    def forward(self,x,order_price,attention_mask):
        """
        x: [batch_size, seq_len] - 用户历史序列（如 coupon id）
        """
        if torch.isnan(x).any() or torch.isinf(x).any():
            print("NaN or Inf detected in x")
        
        if torch.isnan(order_price).any() or torch.isinf(order_price).any():
            print("NaN or Inf detected in coupons_arr")

        if torch.isnan(attention_mask).any() or torch.isinf(attention_mask).any():
            print("NaN or Inf detected in attention_mask")



        batch_size, seq_len = x.size()

        # 位置编码
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)

        # Item + Pos Embedding
        item_emb = self.item_embedding(x)         # [batch, seq_len, dim]
        pos_emb = self.pos_embedding(positions)   # [batch, seq_len, dim]
        
        order_price = order_price.unsqueeze(-1)  # (1024, 30, 1)
        # coupons_price = coupons_price.unsqueeze(-1)  # (1024, 30, 1)
        
        orders_emb = self.embeddingOrder(order_price)

        # coupons_price_emb = self.embedding(coupons_price)

        arr = orders_emb
        arr_norm = torch.nn.functional.normalize(arr, p=2, dim=-1)
        
        x_emb = item_emb + pos_emb + arr_norm
                        # [batch, seq_len, dim]

        # Padding mask: True 为 padding，要 mask 掉

        # pad_mask = (x == 0)

        # Transformer 编码
        x_encoded = self.encoder(x_emb)  # [batch, seq_len, dim]

        # 取最后一个位置的输出（可以换成 avg/sum pooling）
        out = x_encoded[:, -1, :]  # [batch, dim]

        # 分类
        logits = self.classifier(out)  # [batch, num_classes]

        return logits



'''
将我们最后得到的模型进行融合，将上述两个模型进行stack后传入最后一个MLP模型中
'''

class StackResOrderModel(nn.Module):
    def __init__(self,
                num_coupons = 17, # coupons的种类
                embedding_size_gru=32, # embedding层的维数
                gru_hidden_size = 64, # gru层维数
                gru_num_layers = 3, # gru层
                drop_rate = 0.2, # dropout比例
                embed_dim_sas = 64,  # 嵌入维度（券的嵌入维度）
                max_len = 10, # 序列长度（历史序列长度）
                num_heads = 2, # 注意力头数
                num_layers = 2, # Transformer 层数
                dropout = 0.2, # Dropout 比例
                ):
        super(StackResOrderModel, self).__init__()

        self.model1 = StackResTotalPay(
            num_coupons = num_coupons,
            embedding_size = embedding_size_gru, # embedding层的维数
            gru_hidden_size = gru_hidden_size, # gru层的扩充维数
            gru_num_layers = gru_num_layers, # 
            drop_rate = drop_rate
            )
        
        self.model2 = SASRec(
                 num_coupons = num_coupons, # 商品数量（券的数量）  
                 embed_dim = embed_dim_sas,  # 嵌入维度（券的嵌入维度）
                 max_len = max_len,  # 序列长度（历史序列长度）
                 num_heads = num_heads,  # 注意力头数
                 num_layers = num_layers,  # Transformer 层数
                 dropout = dropout,  # Dropout 比例
                )
        
        self.bn = nn.BatchNorm1d(num_coupons)
        
        self.mlp = nn.Sequential(
            nn.Linear(2 * num_coupons, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_coupons),
        )
    
    def forward(self, dataTotalPay, dataResPay,coupons,order_pay,attention_mask):
        output1 = self.model1(dataTotalPay, dataResPay)

        # 对于output1要做一个正则化
        output1 = self.bn(output1)        

        output2 = self.model2(coupons,order_pay,attention_mask)
        
        output = torch.cat((output1, output2), dim=1)

        output = self.mlp(output)

        return output


'''
关于最终模型的最后数据处理类
'''

class StackData(Dataset):
    def __init__(self,
                 dataTotalPay,
                 dataResPay,
                 coupons,
                 labels,
                 max_len = 10
                 ):
        
        self.dataTotalPay = dataTotalPay
        self.dataResPay = dataResPay
        self.coupons = coupons
        self.max_len = max_len
        self.labels = labels
    
    def _pad_and_convert_single(self, seq):
        seq = list(seq)
        if len(seq) < self.max_len:
            padding_value = np.mean(seq) if len(seq) > 0 else 0.0
            seq = seq + [padding_value] * (self.max_len - len(seq))
        else:
            seq = seq[:self.max_len]
        return torch.tensor(seq, dtype=torch.float32)
    
    def __len__(self):
        return len(self.dataTotalPay)

    def __getitem__(self, idx):
        seq = self.coupons[idx]
        price_seq = self.dataTotalPay[idx]

        seq_len = len(seq)
        pad_len = self.max_len - seq_len

        # Padding coupon ID 序列
        if pad_len > 0:
            padded_seq = [0] * pad_len + seq
            attention_mask = [0] * pad_len + [1] * seq_len



            padded_price_seq = [0.0] * pad_len + price_seq
        else:
            padded_seq = seq[-self.max_len:]
            padded_price_seq = price_seq[-self.max_len:]
            attention_mask = [1] * self.max_len
        


        return (
            self._pad_and_convert_single(self.dataTotalPay[idx]),
            self._pad_and_convert_single(self.dataResPay[idx]),
            torch.tensor(padded_seq, dtype=torch.long),
            torch.tensor(padded_price_seq, dtype=torch.float),
            torch.tensor(attention_mask, dtype=torch.long)
        ), torch.tensor(self.labels[idx], dtype=torch.long)
    