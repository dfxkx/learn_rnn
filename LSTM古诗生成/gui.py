# PROJECT_NAME: learn_rnn
# DATE: 2023/7/21
# USER: du_jl
# DESCRIPTION: LSTM古诗生成界面
import tkinter as tk
from tkinter import ttk, messagebox
import torch
from train_word_2_vector import train_word_2_vector

class PoetryGeneratorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("LSTM古诗生成")
        
        # 加载模型和词向量
        self.model = torch.load("../lstm_99.pth", weights_only=False)
        self.hidden_num = 256  # 和train保持一致
        self.all_data, (self.w1, self.index_2_vec, self.vec_2_index) = train_word_2_vector()
        
        self.setup_ui()
        
    def setup_ui(self):
        # 标题
        title_label = tk.Label(self.root, text="LSTM古诗生成", font=("宋体", 16))
        title_label.pack(pady=10)
        
        # 输入框
        input_frame = tk.Frame(self.root)
        input_frame.pack(pady=10)
        
        input_label = tk.Label(input_frame, text="请输入四个字：")
        input_label.pack(side=tk.LEFT, padx=5)
        
        self.input_entry = tk.Entry(input_frame, width=20)
        self.input_entry.pack(side=tk.LEFT, padx=5)
        
        # 生成按钮
        generate_btn = tk.Button(self.root, text="生成古诗", command=self.generate_poetry)
        generate_btn.pack(pady=10)
        
        # 输出框
        output_frame = tk.Frame(self.root)
        output_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        output_label = tk.Label(output_frame, text="生成的诗词：")
        output_label.pack(anchor=tk.W, padx=5)
        
        self.output_text = tk.Text(output_frame, height=10, width=50, font=("宋体", 12))
        self.output_text.pack(pady=5, padx=5, fill=tk.BOTH, expand=True)
        
        # 滚动条
        scrollbar = tk.Scrollbar(output_frame, command=self.output_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.output_text.config(yscrollcommand=scrollbar.set)
        
    def generate_poetry(self):
        # 获取输入
        input_text = self.input_entry.get().strip()
        
        # 验证输入
        if len(input_text) != 4:
            messagebox.showerror("错误", "请输入四个字！")
            return
        
        # 检查输入的字是否在词向量中
        for char in input_text:
            if char not in self.vec_2_index:
                messagebox.showerror("错误", f"字符 '{char}' 不在词库中！")
                return
        
        # 生成古诗
        try:
            poetry = self.generate_head(input_text)
            # 显示结果
            self.output_text.delete(1.0, tk.END)
            self.output_text.insert(tk.END, poetry)
        except Exception as e:
            messagebox.showerror("错误", f"生成古诗时发生错误：{str(e)}")
            
    def generate_head(self, input_text):
        # 生成的古诗
        results = ""
        # 头
        word1, word2, word3, word4 = input_text[0], input_text[1], input_text[2], input_text[3]
        # 索引
        word1_index = self.vec_2_index[word1]
        word2_index = self.vec_2_index[word2]
        word3_index = self.vec_2_index[word3]
        word4_index = self.vec_2_index[word4]

        # 得到第一句
        results += word1
        # （layer_num, batch_num, dihhen_num)
        h_0 = torch.zeros(2, 1, self.hidden_num)
        c_0 = torch.zeros(2, 1, self.hidden_num)
        for i in range(6):
            word_embeding = torch.tensor(self.w1[word1_index].reshape(1,1,-1))
            pre, (h_0, c_0) = self.model(word_embeding, h_0, c_0)
            word_index = int(torch.argmax(pre))
            results += self.index_2_vec[word_index]
        results += '，'
        # 得到第二句
        results += word2
        h_0 = torch.zeros(2, 1, self.hidden_num)
        c_0 = torch.zeros(2, 1, self.hidden_num)
        for i in range(6):
            word_embeding = torch.tensor(self.w1[word2_index].reshape(1,1,-1))
            pre, (h_0, c_0) = self.model(word_embeding, h_0, c_0)
            word_index = int(torch.argmax(pre))
            results += self.index_2_vec[word_index]
        results += '。'
        # 得到第三句
        h_0 = torch.zeros(2, 1, self.hidden_num)
        c_0 = torch.zeros(2, 1, self.hidden_num)
        results += word3
        for i in range(6):
            word_embeding = torch.tensor(self.w1[word3_index].reshape(1, 1, -1))
            pre, (h_0, c_0) = self.model(word_embeding, h_0, c_0)
            word_index = int(torch.argmax(pre))
            results += self.index_2_vec[word_index]
        results += '，'
        # 得到第四句
        results += word4
        h_0 = torch.zeros(2, 1, self.hidden_num)
        c_0 = torch.zeros(2, 1, self.hidden_num)
        for i in range(6):
            word_embeding = torch.tensor(self.w1[word4_index].reshape(1, 1, -1))
            pre, (h_0, c_0) = self.model(word_embeding, h_0, c_0)
            word_index = int(torch.argmax(pre))
            results += self.index_2_vec[word_index]
        results += '。'
        return results

if __name__ == "__main__":
    root = tk.Tk()
    app = PoetryGeneratorGUI(root)
    root.mainloop()