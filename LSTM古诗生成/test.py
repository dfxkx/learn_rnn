# PROJECT_NAME: learn_rnn
# DATE: 2023/7/21
# USER: du_jl
# DESCRIPTION: 生成藏头诗
import torch
import numpy as np
from train_word_2_vector import train_word_2_vector
import tkinter as tk
from tkinter import ttk, messagebox

class PoetryGeneratorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("LSTM古诗生成")
        self.root.geometry("600x400")
        self.root.resizable(True, True)
        
        # 加载模型和词向量
        self.load_model_and_vectors()
        
        # 创建界面
        self.create_widgets()
    
    def load_model_and_vectors(self):
        """加载模型和词向量"""
        try:
            # 加载模型
            self.model = torch.load("lstm_99.pth")
            self.hidden_num = 256  # 和train保持一致
            
            # 加载词向量
            self.all_data, (self.w1, self.index_2_vec, self.vec_2_index) = train_word_2_vector()
            
            print("模型和词向量加载成功")
        except Exception as e:
            messagebox.showerror("错误", f"加载模型或词向量失败：{str(e)}")
            self.root.destroy()
    
    def create_widgets(self):
        """创建界面组件"""
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 创建标题标签
        title_label = ttk.Label(main_frame, text="LSTM古诗生成", font=("SimHei", 16, "bold"))
        title_label.pack(pady=10)
        
        # 创建输入区域
        input_frame = ttk.Frame(main_frame)
        input_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(input_frame, text="请输入四个字：", font=("SimHei", 10)).pack(side=tk.LEFT, padx=5)
        
        self.input_entry = ttk.Entry(input_frame, font=("SimHei", 10), width=20)
        self.input_entry.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        generate_btn = ttk.Button(input_frame, text="生成", command=self.generate_poetry)
        generate_btn.pack(side=tk.LEFT, padx=5)
        
        # 创建输出区域
        output_frame = ttk.LabelFrame(main_frame, text="生成的诗词")
        output_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        self.output_text = tk.Text(output_frame, font=("SimSun", 12), wrap=tk.WORD, padx=10, pady=10)
        self.output_text.pack(fill=tk.BOTH, expand=True)
        
        # 添加滚动条
        scrollbar = ttk.Scrollbar(self.output_text, command=self.output_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.output_text.config(yscrollcommand=scrollbar.set)
    
    def generate_poetry(self):
        """生成藏头诗"""
        # 获取输入
        input_text = self.input_entry.get().strip()
        
        # 验证输入
        if len(input_text) != 4:
            messagebox.showwarning("警告", "请输入四个字！")
            return
        
        try:
            # 清空输出
            self.output_text.delete(1.0, tk.END)
            
            # 生成的古诗
            results = ""
            
            # 提取四个字
            word1, word2, word3, word4 = input_text[0], input_text[1], input_text[2], input_text[3]
            
            # 检查字是否在词向量中
            for word in [word1, word2, word3, word4]:
                if word not in self.vec_2_index:
                    messagebox.showwarning("警告", f"字 '{word}' 不在词向量中！")
                    return
            
            # 获取索引
            word1_index = self.vec_2_index[word1]
            word2_index = self.vec_2_index[word2]
            word3_index = self.vec_2_index[word3]
            word4_index = self.vec_2_index[word4]
            
            # 生成第一句
            results += word1
            h_0 = torch.zeros(2, 1, self.hidden_num)
            c_0 = torch.zeros(2, 1, self.hidden_num)
            for i in range(6):
                word_embeding = torch.tensor(self.w1[word1_index].reshape(1, 1, -1))
                pre, (h_0, c_0) = self.model(word_embeding, h_0, c_0)
                word_index = int(torch.argmax(pre))
                results += self.index_2_vec[word_index]
            results += '，'
            
            # 生成第二句
            results += word2
            h_0 = torch.zeros(2, 1, self.hidden_num)
            c_0 = torch.zeros(2, 1, self.hidden_num)
            for i in range(6):
                word_embeding = torch.tensor(self.w1[word2_index].reshape(1, 1, -1))
                pre, (h_0, c_0) = self.model(word_embeding, h_0, c_0)
                word_index = int(torch.argmax(pre))
                results += self.index_2_vec[word_index]
            results += '。'
            
            # 生成第三句
            results += '\n'
            results += word3
            h_0 = torch.zeros(2, 1, self.hidden_num)
            c_0 = torch.zeros(2, 1, self.hidden_num)
            for i in range(6):
                word_embeding = torch.tensor(self.w1[word3_index].reshape(1, 1, -1))
                pre, (h_0, c_0) = self.model(word_embeding, h_0, c_0)
                word_index = int(torch.argmax(pre))
                results += self.index_2_vec[word_index]
            results += '，'
            
            # 生成第四句
            results += word4
            h_0 = torch.zeros(2, 1, self.hidden_num)
            c_0 = torch.zeros(2, 1, self.hidden_num)
            for i in range(6):
                word_embeding = torch.tensor(self.w1[word4_index].reshape(1, 1, -1))
                pre, (h_0, c_0) = self.model(word_embeding, h_0, c_0)
                word_index = int(torch.argmax(pre))
                results += self.index_2_vec[word_index]
            results += '。'
            
            # 显示结果
            self.output_text.insert(tk.END, results)
            
        except Exception as e:
            messagebox.showerror("错误", f"生成诗词失败：{str(e)}")

def generate_head():
    # 生成的古诗
    results = ""
    # 头
    word1, word2, word3, word4 = input("请输入四个字：")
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
    print(results)

if __name__ == "__main__":
    # 启动GUI界面
    root = tk.Tk()
    app = PoetryGeneratorGUI(root)
    root.mainloop()
else:
    # 保持原有的命令行功能
    model = torch.load("lstm_99.pth")
    hidden_num = 256    # 和train保持一致
    all_data, (w1, index_2_vec, vec_2_index) = train_word_2_vector() # 训练词向量
generate_head() # 生成藏头诗


