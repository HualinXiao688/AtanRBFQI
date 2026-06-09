
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import numpy as np

# ====================== 1. 全局参数配置（优化核心参数） ======================

DTYPE = torch.float64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')  # 强制使用CPU计算
print(f"使用设备: {device}")


# 定义域参数
A = torch.tensor(0.0, dtype=DTYPE, device=device)
B = torch.tensor(1.0, dtype=DTYPE, device=device)
H = torch.tensor(0.1, dtype=DTYPE, device=device)


TEST_FUNCTION = lambda x: torch.sin(2 * torch.pi * x) + 0.5 * torch.sin(torch.pi * x)

# 拟插值核心参数
C_SEARCH_MIN = 1e-3    
C_SEARCH_MAX = 0.2     
C_INIT = 0.1
# 测试配置
TEST_POINTS_NUM = 601

# 优化参数（确保收敛精度）
COARSE_SEARCH_NUM = 52  
FINE_EPOCHS = 8000      # 足够的迭代次数（保证收敛）
FINE_LR = 1.5e-3           
GRAD_CLIP = 1.0         
EPS = 1e-9              

# 调度器参数（关键：通过学习率衰减保证后期收敛）
SCHEDULER_PATIENCE = 20   
SCHEDULER_FACTOR = 0.7    
SCHEDULER_MIN_LR = 1e-8   
SCHEDULER_THRESHOLD = 1e-10  
FINE_SEARCH_RATIO = 0.5   

# ====================== 2. 工具函数 ======================
def calculate_Linf_error(pred: torch.Tensor, label: torch.Tensor) -> float:
    """计算L∞误差（最大绝对误差）"""
    return torch.max(torch.abs(pred - label)).item()

def smooth_Linf_loss(pred: torch.Tensor, label: torch.Tensor, p: int = 4) -> torch.Tensor:
    """用高次p范数逼近L∞损失（可微，保证精度）"""
    return torch.mean(torch.abs(pred - label) ** p) ** (1/p)

# ====================== 3. MQQI拟插值类（保留梯度传递） ======================
class MQQIInterpolator:
    def __init__(self, a, b, h, c, test_func):

        self.a = a
        self.b = b
        self.h = h
        self.test_func = test_func
        
        # 1. 生成节点坐标：显式开启 requires_grad=True（关键1）
        self.x_nodes = torch.linspace(
            a, b, int((b - a) / h) + 1, 
            device=device, dtype=DTYPE,
            requires_grad=True  # 新增：开启节点坐标的梯度跟踪
        )
        
        # 2. 接收 c 时保留其梯度属性（关键2：c 来自 logit_c，需传递梯度）
        self.c = c.to(device, dtype=DTYPE) 
        
        self.n = len(self.x_nodes) - 1
        self.pi = torch.tensor(torch.pi, device=device, requires_grad=True)  # 补充：确保 pi 也有梯度
        
        # 3. 计算节点函数值：因 self.x_nodes 有梯度，self.f_values 自动继承梯度（关键3）
        self.f_values = self.test_func(self.x_nodes)
    
    def phi(self, x, j):
        """计算反正切径向基函数 φ_j(x) = (2/π)(x - x_j) * arctan((x - x_j)/c)"""
        diff = x - self.x_nodes[j]
        return (2.0 / self.pi) * diff * torch.atan(diff / self.c)
    
    def compute_psi_functions(self, x_eval):
        """计算所有的psi函数，按照公式(8)"""
        n = self.n
        m = len(x_eval)
        psi = torch.zeros(m, n + 1, device=device)
        
        # 预计算所有需要的phi值
        phi_vals = torch.zeros(m, n + 1, device=device)
        for j in range(n + 1):
            phi_vals[:, j] = self.phi(x_eval, j)
        
        psi[:, 0] = 0.5 + (phi_vals[:, 1] - (x_eval - self.x_nodes[0])) / (2.0 * (self.x_nodes[1] - self.x_nodes[0]))
        term1_1 = (phi_vals[:, 2] - phi_vals[:, 1]) / (2.0 * (self.x_nodes[2] - self.x_nodes[1]))
        term1_2 = (phi_vals[:, 1] - (x_eval - self.x_nodes[0])) / (2.0 * (self.x_nodes[1] - self.x_nodes[0]))
        psi[:, 1] = term1_1 - term1_2
        
           # j从2到n-2
        for j in range(2, n - 1):  
            term_j1 = (phi_vals[:, j + 1] - phi_vals[:, j]) / (2.0 * (self.x_nodes[j + 1] - self.x_nodes[j]))
            term_j2 = (phi_vals[:, j] - phi_vals[:, j - 1]) / (2.0 * (self.x_nodes[j] - self.x_nodes[j - 1]))
            psi[:, j] = term_j1 - term_j2
        
     
        term_n1_1 = ((self.x_nodes[n] - x_eval) - phi_vals[:, n - 1]) / (2.0 * (self.x_nodes[n] - self.x_nodes[n - 1]))
        term_n1_2 = (phi_vals[:, n - 1] - phi_vals[:, n - 2]) / (2.0 * (self.x_nodes[n - 1] - self.x_nodes[n - 2]))
        psi[:, n - 1] = term_n1_1 - term_n1_2
        psi[:, n] = 0.5 - ((self.x_nodes[n] - x_eval) - phi_vals[:, n - 1]) / (2.0 * (self.x_nodes[n] - self.x_nodes[n - 1]))
        
        return psi
    
    def interpolate(self, x_eval):
        """
        计算准插值 Q_D f(x)，按照公式(7)
        """
        x_eval = x_eval.to(device)
        psi = self.compute_psi_functions(x_eval)
        
        result = (self.f_values[0] * psi[:, 0] + 
                 self.f_values[1] * psi[:, 1] + 
                 torch.sum(self.f_values[2:self.n-1] * psi[:, 2:self.n-1], dim=1) + 
                 self.f_values[self.n-1] * psi[:, self.n-1] + 
                 self.f_values[self.n] * psi[:, self.n])
        return result.squeeze(-1)

# ====================== 4. QI模型类（动态收缩区间） ======================
class QI(nn.Module):
    def __init__(self, c_min: float, c_max: float):
        super(QI, self).__init__()
        self.c_min = torch.tensor(c_min, dtype=DTYPE, device=device)
        self.c_max = torch.tensor(c_max, dtype=DTYPE, device=device)
        
        # 初始值映射（基于粗搜最优c，加速收敛）
        init_ratio = (torch.tensor(C_INIT, dtype=DTYPE, device=device) - self.c_min) / (self.c_max - self.c_min + EPS)
        init_logit = torch.log(init_ratio / (1 - init_ratio + EPS))
        self.logit_c = nn.Parameter(init_logit)

    def forward(self, x):
        ratio = torch.sigmoid(self.logit_c)
        c = self.c_min + ratio * (self.c_max - self.c_min)
        mqqi = MQQIInterpolator(a=A, b=B, h=H, c=c, test_func=TEST_FUNCTION)
        return mqqi.interpolate(x), c

# ====================== 5. 两步法找最优c（无早停，保证精度） ======================
def find_optimal_c():
    # 生成测试数据（固定）
    x_test = torch.linspace(A.item(), B.item(), TEST_POINTS_NUM, device=device, dtype=DTYPE)
    y_label = TEST_FUNCTION(x_test)
    
    
    # ---------------------- 计算初始误差（使用C_INIT参数） ----------------------
    print("="*60)
    print("初始误差计算（使用初始参数 C_INIT = {}".format(C_INIT))
    print("="*60)
    # 计算初始参数对应的误差
    init_c_tensor = torch.tensor(C_INIT, dtype=DTYPE, device=device)
    init_mqqi = MQQIInterpolator(a=A, b=B, h=H, c=init_c_tensor, test_func=TEST_FUNCTION)
    init_pred = init_mqqi.interpolate(x_test)
    initial_error = calculate_Linf_error(init_pred, y_label)
    print(f"初始参数c={C_INIT}时的L∞误差: {initial_error:.8f}")
    

    # ---------------------- 第一步：网格粗搜（快速定位最优区间） ----------------------
    print("="*60)
    print("第一步：网格粗搜（区间 [{:.4f}, {:.2f}]）".format(C_SEARCH_MIN, C_SEARCH_MAX))
    print("="*60)
    
    c_coarse_list = torch.linspace(C_SEARCH_MIN, C_SEARCH_MAX, COARSE_SEARCH_NUM, device=device, dtype=DTYPE)
    error_coarse_list = []
    
    for idx, c in enumerate(c_coarse_list):
        mqqi = MQQIInterpolator(a=A, b=B, h=H, c=c, test_func=TEST_FUNCTION)
        pred = mqqi.interpolate(x_test)
        error = calculate_Linf_error(pred, y_label)
        error_coarse_list.append(error)
           
    # 粗搜最优值
    error_coarse_np = np.array(error_coarse_list)
    coarse_best_idx = np.argmin(error_coarse_np)
    coarse_best_c = c_coarse_list[coarse_best_idx].item()
    coarse_best_error = error_coarse_np[coarse_best_idx]
    
    print(f"\n粗搜最优结果：c={coarse_best_c:.8f} | L∞误差={coarse_best_error:.8f}")

    # ---------------------- 第二步：梯度精调（无早停，足够迭代次数保证精度） ----------------------
    fine_c_min = max(C_SEARCH_MIN, coarse_best_c * (1 - FINE_SEARCH_RATIO))
    fine_c_max = min(C_SEARCH_MAX, coarse_best_c * (1 + FINE_SEARCH_RATIO))
    print("\n" + "="*60)
    print(f"第二步：梯度精调（无早停，区间 [{fine_c_min:.8f}, {fine_c_max:.8f}]）")
    print(f"迭代轮次：{FINE_EPOCHS} | 初始学习率：{FINE_LR} | 学习率下限：{SCHEDULER_MIN_LR}")
    print("="*60)
    
    # 初始化模型（收缩区间）
    model = QI(c_min=fine_c_min, c_max=fine_c_max)

    # 重置初始值为粗搜最优c（加速收敛）
    coarse_best_c_tensor = torch.tensor(coarse_best_c, dtype=DTYPE, device=device)
    init_ratio = (coarse_best_c_tensor - model.c_min) / (model.c_max - model.c_min + EPS)
    init_logit = torch.log(init_ratio / (1 - init_ratio + EPS))
    model.logit_c.data = init_logit
    
    # 优化器（经典Adam参数，保证稳定性）
    optimizer = optim.Adam(
        model.parameters(), 
        lr=FINE_LR,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    # 学习率调度器
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        threshold=SCHEDULER_THRESHOLD,
        min_lr=SCHEDULER_MIN_LR,
        verbose=True
    )
    
    # 记录训练过程
    fine_best_c = coarse_best_c
    fine_best_error = coarse_best_error
    loss_history = []
    error_history = []
    c_history = []
    
   
    for epoch in range(FINE_EPOCHS):
        model.train()
        # 前向传播
        pred, current_c = model(x_test)
        loss = smooth_Linf_loss(pred, y_label, p=4)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)  # 防止梯度爆炸
        optimizer.step()
        
        scheduler.step(loss)
        
        current_error = calculate_Linf_error(pred, y_label)

        loss_history.append(loss.item())
        error_history.append(current_error)
        c_history.append(current_c.item())
        

        if current_error < fine_best_error:
            fine_best_error = current_error
            fine_best_c = current_c.item()
        
        # 打印进度
        if (epoch + 1) % 1000 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"精调轮次: {epoch+1:5d}/{FINE_EPOCHS} | 学习率: {current_lr:.8f} | "
                  f"当前c: {current_c.item():.8f} | 当前L∞误差: {current_error:.8f} | "
                  f"最优误差: {fine_best_error:.8f}")
    
    print(f"\n精调完成！共执行 {FINE_EPOCHS} 轮迭代")


    # 返回最终结果
    return {
        "initial_c": C_INIT,  
        "initial_error": initial_error,  
        "coarse_best_c": coarse_best_c,
        "coarse_best_error": coarse_best_error,
        "fine_best_c": fine_best_c,
        "fine_best_error": fine_best_error,
        "c_search_range": [C_SEARCH_MIN, C_SEARCH_MAX],
        "fine_search_range": [fine_c_min, fine_c_max]
    }

# ====================== 6. 主程序执行 ======================
if __name__ == "__main__":
    optimal_result = find_optimal_c()
    
    # 打印最终结果汇总
    print("\n" + "="*60)
    print("最优c搜索结果汇总（无早停版）")
    print("="*60)
    print(f"初始参数c：{optimal_result['initial_c']:.9f} | 初始误差：{optimal_result['initial_error']:.9f}")
    print(f"全局搜索区间：[{optimal_result['c_search_range'][0]}, {optimal_result['c_search_range'][1]}]")
    print(f"精调收缩区间：[{optimal_result['fine_search_range'][0]:.8f}, {optimal_result['fine_search_range'][1]:.8f}]")
    print(f"粗搜最优c：{optimal_result['coarse_best_c']:.9f} | 误差：{optimal_result['coarse_best_error']:.9f}")
    print(f"精调最优c：{optimal_result['fine_best_c']:.9f} | 误差：{optimal_result['fine_best_error']:.9f}")
    print(f"误差改善量：{optimal_result['coarse_best_error'] - optimal_result['fine_best_error']:.9f}")
    if optimal_result['coarse_best_error'] > 0:
        improvement_rate = (optimal_result['coarse_best_error'] - optimal_result['fine_best_error']) / optimal_result['coarse_best_error'] * 100
        print(f"误差改善率：{improvement_rate:.2f}%")
    print("="*60)
