# PROJECT_NAME: learn_rnn
# DATE: 2023/7/21
# USER: du_jl
# DESCRIPTION: LSTM古诗生成界面
import tkinter as tk
from tkinter import ttk
import torch
import numpy as np
from train_word_2_vector import train_word_2_vector

# 加载模型和词向量
model = torch.load("lstm_99.pth")
hidden_num = 256  # 和train保持一致
all_data, (w1, index_2_vec, vec_2_index) = train_word_2_vector()  # 训练词向量

def generate_poetry():
    """生成藏头诗"""
    # 获取用户输入的四个字
    input_text = entry.get().strip()
    if len(input_text) != 4:
        output_text.delete(1.0, tk.END)
        output_text.insert(tk.END, "请输入四个字！")
        return
    
    # 生成的古诗
    results = ""
    # 头
    word1, word2, word3, word4 = input_text[0], input_text[1], input_text[2], input_text[3]
    
    # 检查输入的字是否在词向量中
    if word1 not in vec_2_index or word2 not in vec_2_index or word3 not in vec_2_index or word4 not in vec_2_index:
        output_text.delete(1.0, tk.END)
        output_text.insert(tk.END, "输入的字不在词库中！")
        return
    
    # 索引
    word1_index = vec_2_index[word1]
    word2_index = vec_2_index[word2]
    word3_index = vec_2_index[word3]
    word4_index = vec_2_index[word4]

    # 得到第一句
    results += word1
    # （layer_num, batch_num, dihhen_num)
    h_0 = torch.zeros(2, 1, hidden_num)
    c_0 = torch.zeros(2, 1, hidden_num)
    for i in range(6):
        word_embeding = torch.tensor(w1[word1_index].reshape(1,1,-1))
        pre, (h_0, c_0) = model(word_embeding, h_0, c_0)
        word_index = int(torch.argmax(pre))
        results += index_2_vec[word_index]
    results += '，'
    # 得到第二句
    results += word2
    h_0 = torch.zeros(2, 1, hidden_num)
    c_0 = torch.zeros(2, 1, hidden_num)
    for i in range(6):
        word_embeding = torch.tensor(w1[word2_index].reshape(1,1,-1))
        pre, (h_0, c_0) = model(word_embeding, h_0, c_0)
        word_index = int(torch.argmax(pre))
        results += index_2_vec[word_index]
    results += '。'
    # 得到第三句
    h_0 = torch.zeros(2, 1, hidden_num)
    c_0 = torch.zeros(2, 1, hidden_num)
    results += word3
    for i in range(6):
        word_embeding = torch.tensor(w1[word3_index].reshape(1, 1, -1))
        pre, (h_0, c_0) = model(word_embeding, h_0, c_0)
        word_index = int(torch.argmax(pre))
        results += index_2_vec[word_index]
    results += '，'
    # 得到第四句
    results += word4
    h_0 = torch.zeros(2, 1, hidden_num)
    c_0 = torch.zeros(2, 1, hidden_num)
    for i in range(6):
        word_embeding = torch.tensor(w1[word4_index].reshape(1, 1, -1))
        pre, (h_0, c_0) = model(word_embeding, h_0, c_0)
        word_index = int(torch.argmax(pre))
        results += index_2_vec[word_index]
    results += '。'
    
    # 显示结果
    output_text.delete(1.0, tk.END)
    output_text.insert(tk.END, results)

# 创建Tkinter窗口
window = tk.Tk()
window.title("LSTM古诗生成")
window.geometry("400x300")

# 添加标题
label_title = ttk.Label(window, text="LSTM古诗生成", font=("Arial", 16))
label_title.pack(pady=10)

# 添加输入框
label_input = ttk.Label(window, text="请输入四个字：")
label_input.pack(pady=5)
entry = ttk.Entry(window, width=30)
entry.pack(pady=5)

# 添加生成按钮
button_generate = ttk.Button(window, text="生成古诗", command=generate_poetry)
button_generate.pack(pady=10)

# 添加输出框
label_output = ttk.Label(window, text="生成的诗词：")
label_output.pack(pady=5)
output_text = tk.Text(window, width=40, height=10)
output_text.pack(pady=5)

# 运行窗口
window.mainloop()