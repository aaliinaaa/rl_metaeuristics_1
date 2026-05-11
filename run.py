import sys
import math
import random
import pickle
import os
import time
import numpy as np
from numba import njit
import pygame

import matplotlib
matplotlib.use('Agg')  # сохраняем в файл
import matplotlib.pyplot as plt
from scipy import stats

# Проверка аргумента запуска
MODE_TRAIN = "--train" in sys.argv
PT_MODE = "--pt" in sys.argv
RISK_MODE = False
for arg in sys.argv:
    if arg.startswith("--risk="):
        RISK_MODE = True
        try:
            RISK_ETA = float(arg.split("=",1)[1])
        except:
            RISK_ETA = 1.0

# Цвета
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (230, 230, 230)
GRAY_ALPHA = (230, 230, 230, 100)
DARK_GRAY = (150, 150, 150) 
OBSTACLE_COLOR = (50, 50, 50)
GREEN_ALPHA = (0, 200, 0, 100)
BLUE = (0, 100, 255)
RED = (255, 50, 50)
RED_ALPHA = (255, 100, 100, 150)

COLOR_RATIONAL = (100, 150, 255)      # синий
COLOR_PT = (100, 200, 100)            # зелёный
COLOR_RISK = (255, 150, 100)          # оранжевый
COLOR_ACTIVE = (255, 220, 100)        # жёлтый — активный режим

WIND_ARROW_SCALE = 15.0
CELL_SCALE = 40

# ================= КОНСТАНТЫ (ВАРИАНТ 1) =================
WORLD_W = 24.0
WORLD_H = 12.0
TARGET_X = 21.5
TARGET_Y = 8.5
TARGET_R = 0.9
CHARGE_POWER = 0.025

START_MEAN_X = 3.5
START_MEAN_Y = 6.0
START_SIGMA = 1.8
START_LIMIT_X = np.array([1.0, 7.0])
START_LIMIT_Y = np.array([2.0, 10.0])

OBSTACLES_FLAT = np.array([
    10.0, 2.0, 11.5, 5.5,
    13.0, 7.0, 14.5, 10.0,
    16.5, 3.5, 18.0, 6.5,
    19.0, 9.0, 20.5, 11.5
], dtype=np.float64)
NUM_OBSTACLES = 4

WIND_MIN = -0.11
WIND_MAX = 0.11
WIND_UPDATE_INTERVAL = 15

ACTION_SPEEDS = np.array([0.10, 0.25, 0.40, 0.60], dtype=np.float64) 
NUM_ACTION_SPEEDS = len(ACTION_SPEEDS)
DIRECTIONS = np.array([0.0, math.pi/2, math.pi, 3*math.pi/2], dtype=np.float64)
NUM_DIRECTIONS = len(DIRECTIONS)
NUM_ACTIONS = NUM_DIRECTIONS * NUM_ACTION_SPEEDS

GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.997 # затухание 
ALPHA_START = 0.6

MAX_STEPS = 200
BATTERY_SUCCESS_THRESHOLD = 0.90
BATTERY_FAIL_THRESHOLD = 0.04
SUCCESS_TIME_LIMIT = 140

# Награды 
REWARD_SUCCESS_TRAIN = 90.0 
REWARD_SUCCESS_TEST = 90.0  
REWARD_FAIL = -170.0
REWARD_STEP_BASE = -1.0
REWARD_STEP_V_COEF = -0.030
REWARD_CHARGE_BONUS = 0.12 * CHARGE_POWER

DISC_X_BINS = 14
DISC_Y_BINS = 14
DISC_B_BINS = 12
DISC_V_BINS = 4
Q_SHAPE = (DISC_X_BINS, DISC_Y_BINS, DISC_B_BINS, DISC_V_BINS, NUM_ACTIONS)

FILE_PATH_RATIONAL   = "q_table_rational.pkl"
FILE_PATH_PT         = "q_table_pt.pkl"
FILE_PATH_RISK       = "u_table_risk_eta{eta}.pkl"

def get_model_path(agent_type="rational", eta=None):
    if agent_type == "rational":
        return FILE_PATH_RATIONAL
    elif agent_type == "pt":
        return FILE_PATH_PT
    elif agent_type == "risk" and eta is not None:
        return FILE_PATH_RISK.format(eta=eta)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

# ================= NUMBA FUNCTIONS =================

ALPHA_PT = 0.88
BETA_PT = 0.88
LAMBDA_PT = 2.35

@njit(cache=True, fastmath=True)
def check_collision_numba(x, y, obstacles_flat, num_obs):
    for i in range(num_obs):
        idx = i << 2
        if obstacles_flat[idx] <= x <= obstacles_flat[idx+2] and \
           obstacles_flat[idx+1] <= y <= obstacles_flat[idx+3]:
            return True
    return False

@njit(cache=True, fastmath=True)
def get_state_index_numba(x, y, b, v_idx):
    dx = TARGET_X - x
    dy = TARGET_Y - y
    if dx < -12.0: dx = -12.0
    elif dx > 12.0: dx = 12.0
    if dy < -12.0: dy = -12.0
    elif dy > 12.0: dy = 12.0
    
    bin_x = int((dx + 12.0) * (DISC_X_BINS / 24.0))
    bin_y = int((dy + 12.0) * (DISC_Y_BINS / 24.0))
    if bin_x < 0: bin_x = 0
    elif bin_x >= DISC_X_BINS: bin_x = DISC_X_BINS - 1
    if bin_y < 0: bin_y = 0
    elif bin_y >= DISC_Y_BINS: bin_y = DISC_Y_BINS - 1
    
    bin_b = int(b * DISC_B_BINS)
    if bin_b < 0: bin_b = 0
    elif bin_b >= DISC_B_BINS: bin_b = DISC_B_BINS - 1
    
    if v_idx < 0: v_idx = 0
    elif v_idx >= DISC_V_BINS: v_idx = DISC_V_BINS - 1
    
    return bin_x, bin_y, bin_b, v_idx

@njit(cache=True, fastmath=True)
def step_environment_numba(x, y, battery, step_count, wind_x, wind_y, wind_timer, 
                           last_v_idx, q_table, epsilon, obstacles_flat, num_obs, rng_seed,
                           prev_dist_sq, is_training):
    state = rng_seed
    state = (state * 1103515245 + 12345) & 0x7fffffff
    rand_eps = state * 2.3283064365386963e-10
    
    bx, by, bb, bv = get_state_index_numba(x, y, battery, last_v_idx)
    
    if rand_eps < epsilon:
        state = (state * 1103515245 + 12345) & 0x7fffffff
        action_idx = int(state * (NUM_ACTIONS * 2.3283064365386963e-10))
    else:
        q_vals = q_table[bx, by, bb, bv, :]
        max_q = q_vals[0]
        best_a = 0
        for a in range(1, NUM_ACTIONS):
            if q_vals[a] > max_q:
                max_q = q_vals[a]
                best_a = a
        action_idx = best_a
    
    speed_idx = action_idx % NUM_ACTION_SPEEDS
    dir_idx = action_idx // NUM_ACTION_SPEEDS
    v_target = ACTION_SPEEDS[speed_idx]
    theta = DIRECTIONS[dir_idx]
    
    new_wt = wind_timer + 1
    new_wx, new_wy = wind_x, wind_y
    
    if new_wt >= WIND_UPDATE_INTERVAL:
        new_wt = 0
        state = (state * 1103515245 + 12345) & 0x7fffffff
        r1 = state * 2.3283064365386963e-10
        new_wx = r1 * (WIND_MAX - WIND_MIN) + WIND_MIN
        state = (state * 1103515245 + 12345) & 0x7fffffff
        r2 = state * 2.3283064365386963e-10
        new_wy = r2 * (WIND_MAX - WIND_MIN) + WIND_MIN
    
    desired_x = x + v_target * math.cos(theta) + new_wx
    desired_y = y + v_target * math.sin(theta) + new_wy
    
    actual_x = x
    actual_y = y
    actual_dx = 0.0
    actual_dy = 0.0
    
    if not check_collision_numba(desired_x, desired_y, obstacles_flat, num_obs):
        if desired_x < 0.0: desired_x = 0.0
        elif desired_x > WORLD_W: desired_x = WORLD_W
        if desired_y < 0.0: desired_y = 0.0
        elif desired_y > WORLD_H: desired_y = WORLD_H
        actual_x = desired_x
        actual_y = desired_y
        actual_dx = actual_x - x
        actual_dy = actual_y - y
    
    wind_mag_sq = new_wx*new_wx + new_wy*new_wy
    drain = 0.018 * (v_target*v_target) + 0.003 * wind_mag_sq + 0.002 * v_target
    
    dist_sq = (actual_x - TARGET_X)**2 + (actual_y - TARGET_Y)**2
    in_zone = dist_sq < (TARGET_R * TARGET_R)
    
    new_battery = battery - drain
    if in_zone:
        new_battery += CHARGE_POWER
        if new_battery > 1.0: new_battery = 1.0
    
    done = False
    success = False
    reason_code = 0
    new_step = step_count + 1
    
    if new_battery < BATTERY_FAIL_THRESHOLD:
        done = True; reason_code = 2
    elif new_step >= MAX_STEPS:
        done = True; reason_code = 3
    elif in_zone and new_battery > BATTERY_SUCCESS_THRESHOLD and new_step <= SUCCESS_TIME_LIMIT:
        done = True; success = True; reason_code = 1
    
    # Расчет награды строго по методичке (п. 5.5)
    reward = 0.0
    if reason_code == 1:
        # Используем повышенную награду только при обучении
        reward = REWARD_SUCCESS_TRAIN if is_training else REWARD_SUCCESS_TEST
    elif reason_code == 2:
        reward = REWARD_FAIL
    else:
        reward = REWARD_STEP_BASE + REWARD_STEP_V_COEF * (v_target*v_target)
        if in_zone:
            reward += REWARD_CHARGE_BONUS
        
    next_v_idx = speed_idx
    nbx, nby, nbb, nbv = get_state_index_numba(actual_x, actual_y, new_battery, next_v_idx)
    
    return (actual_x, actual_y, new_battery, new_step, new_wx, new_wy, new_wt, 
            done, success, reason_code, reward, action_idx, 
            nbx, nby, nbb, nbv, bx, by, bb, bv, actual_dx, actual_dy, speed_idx, state, dist_sq)

@njit(cache=True, fastmath=True)
def update_q_numba(q_table, bx, by, bb, bv, action_idx, reward, 
                   nbx, nby, nbb, nbv, done, gamma, alpha):
    """Классическое Q-learning обновление (уравнения 7-9 методички)"""
    if done:
        target = reward
    else:
        max_q_next = q_table[nbx, nby, nbb, nbv, 0]
        for a in range(1, NUM_ACTIONS):
            val = q_table[nbx, nby, nbb, nbv, a]
            if val > max_q_next: max_q_next = val
        target = reward + gamma * max_q_next
    
    td_error = target - q_table[bx, by, bb, bv, action_idx]
    q_table[bx, by, bb, bv, action_idx] += alpha * td_error

@njit(cache=True, fastmath=True)
def update_u_numba(u_table, eta_raw, bx, by, bb, bv, action_idx, reward,
                   nbx, nby, nbb, nbv, done, gamma, alpha):
    """
    Риск-чувствительное обновление в U-пространстве.
    eta_raw: именной параметр из методички {0.5, 1.0, 2.0}
    """
    # === МАСШТАБИРОВАНИЕ η ===
    # Награды в диапазоне [-170, +90], характерный масштаб ~170
    # Без масштабирования exp(-η·r) переполняется
    R_SCALE = 170.0
    eta = eta_raw / R_SCALE  # η_eff: 0.5→0.0029, 1.0→0.0059, 2.0→0.012
    
    # Экспоненциальное преобразование награды
    exp_arg = -eta * reward
    
    # Мягкий клиппинг для полной безопасности
    if exp_arg > 5.0:
        exp_arg = 5.0
    elif exp_arg < -5.0:
        exp_arg = -5.0
    
    exp_neg_eta_r = math.exp(exp_arg)
    
    if done:
        target_u = exp_neg_eta_r
    else:
        # min_a' U(s', a') — минимум в U-пространстве
        min_u_next = u_table[nbx, nby, nbb, nbv, 0]
        for a in range(1, NUM_ACTIONS):
            val = u_table[nbx, nby, nbb, nbv, a]
            if val < min_u_next:
                min_u_next = val
        
        # Защита от 0 и отрицательных U
        if min_u_next < 1e-10:
            min_u_next = 1e-10
        
        target_u = exp_neg_eta_r * (min_u_next ** gamma)
    
    # Клиппинг target_u
    if target_u > 100.0:
        target_u = 100.0
    elif target_u < 1e-10:
        target_u = 1e-10
    
    # Обновление U (уравнение 20 методички)
    old_u = u_table[bx, by, bb, bv, action_idx]
    new_u = (1.0 - alpha) * old_u + alpha * target_u
    
    if new_u > 100.0:
        new_u = 100.0
    elif new_u < 1e-10:
        new_u = 1e-10
    
    u_table[bx, by, bb, bv, action_idx] = new_u

# ================= AGENT CLASS =================

class Agent:
    def __init__(self, agent_type="rational"):
        self.agent_type = agent_type
        self.q_table = np.zeros(Q_SHAPE, dtype=np.float64)
        self.epsilon = EPSILON_START
        self.alpha = ALPHA_START
        self.gamma = GAMMA
        self.ep_count = 0
        self.successes = 0
        self.fails = 0
        self.fail_bat = 0
        self.fail_steps = 0
        self.rewards = []
        self.seed = random.randint(0, 2**31)

        self.episode_rewards_history = []       # Награда за каждый эпизод
        self.episode_steps_history = []         # Длина эпизода
        self.episode_success_history = []       # 1 = успех, 0 = провал
        self.episode_final_battery_history = [] # Финальный заряд
        self.episode_collisions_history = []    # Число коллизий за эпизод
        self.trajectories = []                  # Траектории

    def get_file_path(self):
        if self.agent_type == "pt":
            return FILE_PATH_PT
        return FILE_PATH_RATIONAL
    
    def reset_env(self):
        while True:
            x = random.gauss(START_MEAN_X, START_SIGMA)
            y = random.gauss(START_MEAN_Y, START_SIGMA)
            if START_LIMIT_X[0] <= x <= START_LIMIT_X[1] and START_LIMIT_Y[0] <= y <= START_LIMIT_Y[1]:
                break
        
        init_dist_sq = (x - TARGET_X)**2 + (y - TARGET_Y)**2

        self.current_episode_collisions = 0
        
        return {
            'x': x, 'y': y, 'bat': 1.0, 'step': 0,
            'wx': random.uniform(WIND_MIN, WIND_MAX),
            'wy': random.uniform(WIND_MIN, WIND_MAX), 'wt': 0,
            'done': False, 'success': False, 'rc': 0,
            'v_idx': 0, 'a_idx': 0, 'dx': 0.0, 'dy': 0.0,
            'dist_sq': init_dist_sq,
            'ep_reward': 0.0,
            'traj': [(x,y)]
        }
    
    def save(self, path=None):
        """Сохранение модели. Если path не указан — используется стандартный путь агента"""
        if path is None:
            path = self.get_file_path()
        
        data = {
            'q': self.q_table, 'eps': self.epsilon, 'ep': self.ep_count, 
            'suc': self.successes, 'fail': self.fails, 
            'fbat': self.fail_bat, 'fsteps': self.fail_steps,
            'seed': self.seed,
            'agent_type': self.agent_type  # Сохраняем тип для проверки
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Model saved to {path}")

    def load(self, path=None):
        """Загрузка модели. Если path не указан — используется стандартный путь агента"""
        if path is None:
            path = self.get_file_path()
        
        if os.path.exists(path):
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.q_table = data['q']
            self.epsilon = data['eps']
            self.ep_count = data['ep']
            self.successes = data['suc']
            self.fails = data['fail']
            self.fail_bat = data.get('fbat', 0)
            self.fail_steps = data.get('fsteps', 0)
            self.seed = data.get('seed', random.randint(0, 2**31))
            # Проверка типа агента
            loaded_type = data.get('agent_type', 'rational')
            if loaded_type != self.agent_type:
                print(f"WARNING: Loaded model is '{loaded_type}', but agent is '{self.agent_type}'")
            print(f"Model loaded from {path}")
            return True
        else:
            print(f"No model found at {path}. Starting fresh.")
            return False
        
# ================= RISK-SENSITIVE AGENT CLASS =================

class RiskSensitiveAgent:
    def __init__(self, eta=1.0):
        self.agent_type = "risk"
        self.eta = eta
        # Q-таблица для политики (argmax)
        self.q_table = np.zeros(Q_SHAPE, dtype=np.float64)
        # U-таблица для обучения: U(s,a) = exp(-η * Q(s,a))
        self.u_table = np.ones(Q_SHAPE, dtype=np.float64)
        self.epsilon = EPSILON_START
        self.alpha = ALPHA_START
        self.gamma = GAMMA
        self.ep_count = 0
        self.successes = 0
        self.fails = 0
        self.fail_bat = 0
        self.fail_steps = 0
        self.rewards = []
        self.seed = random.randint(0, 2**31)

        self.episode_rewards_history = []      # Награда за каждый эпизод
        self.episode_steps_history = []        # Длина эпизода
        self.episode_success_history = []      # 1 = успех, 0 = провал
        self.episode_final_battery_history = [] # Финальный заряд
        self.episode_collisions_history = []   # Число коллизий за эпизод
        self.trajectories = []                  # Траектории (последние 10)
        self.current_episode_collisions = 0    # Счётчик коллизий текущего эпизода

    def get_file_path(self):
        return FILE_PATH_RISK.format(eta=self.eta)
    
    def reset_env(self):
        while True:
            x = random.gauss(START_MEAN_X, START_SIGMA)
            y = random.gauss(START_MEAN_Y, START_SIGMA)
            if START_LIMIT_X[0] <= x <= START_LIMIT_X[1] and START_LIMIT_Y[0] <= y <= START_LIMIT_Y[1]:
                break
        
        init_dist_sq = (x - TARGET_X)**2 + (y - TARGET_Y)**2

        self.current_episode_collisions = 0
        
        return {
            'x': x, 'y': y, 'bat': 1.0, 'step': 0,
            'wx': random.uniform(WIND_MIN, WIND_MAX),
            'wy': random.uniform(WIND_MIN, WIND_MAX), 'wt': 0,
            'done': False, 'success': False, 'rc': 0,
            'v_idx': 0, 'a_idx': 0, 'dx': 0.0, 'dy': 0.0,
            'dist_sq': init_dist_sq,
            'ep_reward': 0.0,
            'traj': [(x,y)]
        }
    
    def get_q_from_u(self, bx, by, bb, bv, action_idx):
        """Обратное преобразование: Q = -1/η * log(U)"""
        u_val = self.u_table[bx, by, bb, bv, action_idx]
        # Защита от log(0) и отрицательных U
        u_val = max(u_val, 1e-10)
        return -1.0 / self.eta * math.log(u_val)
    
    def get_all_q(self, bx, by, bb, bv):
        """Получить все Q-значения для состояния (для argmax политики)"""
        q_vals = np.zeros(NUM_ACTIONS, dtype=np.float64)
        for a in range(NUM_ACTIONS):
            q_vals[a] = self.get_q_from_u(bx, by, bb, bv, a)
        return q_vals
    
    def save(self, path=None):
        if path is None:
            path = self.get_file_path()
        data = {
            'q': self.q_table, 'u': self.u_table, 'eta': self.eta,
            'eps': self.epsilon, 'ep': self.ep_count, 
            'suc': self.successes, 'fail': self.fails, 
            'fbat': self.fail_bat, 'fsteps': self.fail_steps,
            'seed': self.seed,
            'agent_type': self.agent_type
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Risk-sensitive model saved to {path}")

    def load(self, path=None):
        if path is None:
            path = self.get_file_path()
        if os.path.exists(path):
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.q_table = data['q']
            self.u_table = data['u']
            self.eta = data.get('eta', 1.0)
            self.epsilon = data['eps']
            self.ep_count = data['ep']
            self.successes = data['suc']
            self.fails = data['fail']
            self.fail_bat = data.get('fbat', 0)
            self.fail_steps = data.get('fsteps', 0)
            self.seed = data.get('seed', random.randint(0, 2**31))
            loaded_type = data.get('agent_type', 'risk')
            if loaded_type != self.agent_type:
                print(f"WARNING: Loaded model is '{loaded_type}', but agent is '{self.agent_type}'")
            print(f"Risk-sensitive model loaded from {path}")
            return True
        else:
            print(f"No risk-sensitive model found at {path}. Starting fresh.")
            return False

# ================= TRAINING LOOP =================

def run_training(agent_type="rational"):
    """Обучение рационального или PT-агента"""
    agent = Agent(agent_type=agent_type)
    env = agent.reset_env()
    
    target_eps = 15000
    curr_eps = 0
    ep_reward = 0.0
    
    # Инициализация numba
    _ = step_environment_numba(0,0,1,0,0,0,0,0, agent.q_table, 0, OBSTACLES_FLAT, 1, 123, 100.0, True)
    _ = update_q_numba(agent.q_table, 0,0,0,0,0,0, 0,0,0,0, True, 0.99, 0.5)
    print(f"Старт обучения: {agent_type} агент")
    
    start_time = time.time()
    
    while curr_eps < target_eps:
        if env['done']:
            agent.ep_count += 1
            if env['success']: 
                agent.successes += 1
            else: 
                agent.fails += 1
                if env['rc'] == 2: 
                    agent.fail_bat += 1
                elif env['rc'] == 3: 
                    agent.fail_steps += 1
            
            agent.rewards.append(ep_reward)
            if len(agent.rewards) > 150: 
                agent.rewards.pop(0)
            
            # === СОХРАНЕНИЕ ИСТОРИИ ===
            agent.episode_rewards_history.append(ep_reward)
            agent.episode_steps_history.append(env['step'])
            agent.episode_success_history.append(1.0 if env['success'] else 0.0)
            agent.episode_final_battery_history.append(env['bat'])
            agent.episode_collisions_history.append(agent.current_episode_collisions)
            
            # Сохраняем траекторию (последние 10 успешных)
            if env['success'] and len(agent.trajectories) < 10:
                agent.trajectories.append(list(env['traj']))
            
            curr_eps += 1
            
            if curr_eps % 500 == 0:
                avg_r = sum(agent.rewards)/len(agent.rewards)
                elapsed = time.time() - start_time
                eps_per_sec = curr_eps / elapsed if elapsed > 0 else 0
                success_rate = 100 * agent.successes / curr_eps
                print(f"Ep: {curr_eps}/{target_eps} | Succ: {agent.successes} ({success_rate:.2f}%) | BatFail: {agent.fail_bat} | StepFail: {agent.fail_steps} | AvgR: {avg_r:.1f} | Speed: {eps_per_sec:.1f} ep/s")
            
            env = agent.reset_env()
            agent.current_episode_collisions = 0  # Сброс счётчика
            ep_reward = 0.0
            
        else:
            res = step_environment_numba(
                env['x'], env['y'], env['bat'], env['step'],
                env['wx'], env['wy'], env['wt'], env['v_idx'],
                agent.q_table, agent.epsilon, OBSTACLES_FLAT, NUM_OBSTACLES, agent.seed,
                env['dist_sq'], True
            )
            
            nx, ny, nb, ns, nwx, nwy, nwt, ndone, nsuc, nrc, reward, na, \
            nbx, nby, nbb, nbv, bx, by, bb, bv, ndx, ndy, nvidx, nseed, new_dist_sq = res
            
            # Подсчёт коллизий
            speed_used = ACTION_SPEEDS[na % NUM_ACTION_SPEEDS]
            if speed_used > 0.01 and abs(ndx) < 0.001 and abs(ndy) < 0.001:
                agent.current_episode_collisions += 1
            
            # Обновление Q
            learning_reward = reward
            if PT_MODE and agent_type == "pt":
                if reward >= 0:
                    learning_reward = reward ** ALPHA_PT
                else:
                    learning_reward = -LAMBDA_PT * ((-reward) ** BETA_PT)
            
            update_q_numba(agent.q_table, bx, by, bb, bv, na, learning_reward,
                           nbx, nby, nbb, nbv, ndone, agent.gamma, agent.alpha)
            
            env['x'], env['y'], env['bat'], env['step'] = nx, ny, nb, ns
            env['wx'], env['wy'], env['wt'] = nwx, nwy, nwt
            env['dist_sq'] = new_dist_sq
            env['done'], env['success'], env['rc'] = ndone, nsuc, nrc
            env['dx'], env['dy'], env['v_idx'], env['a_idx'] = ndx, ndy, nvidx, na
            agent.seed = nseed
            ep_reward += reward

            env['traj'].append((nx, ny))
        
        if agent.epsilon > EPSILON_MIN:
            agent.epsilon *= EPSILON_DECAY

    total_time = time.time() - start_time
    print(f"\nОбучение завершено! Время: {total_time:.2f}s")
    print(f"Успехов: {agent.successes} / {target_eps} ({100*agent.successes/target_eps:.2f}%)")
    
    # === СОХРАНЕНИЕ ИСТОРИИ ===
    history = {
        'rewards_history': agent.episode_rewards_history,
        'steps_history': agent.episode_steps_history,
        'success_history': agent.episode_success_history,
        'final_battery_history': agent.episode_final_battery_history,
        'collisions_history': agent.episode_collisions_history,
        'trajectories': agent.trajectories
    }
    
    history_path = agent.get_file_path().replace('.pkl', '_history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"История обучения сохранена: {history_path}")
    
    agent.save()
    # После сохранения истории:
    print(f"DEBUG: Сохранено {len(agent.trajectories)} траекторий")
    print(f"DEBUG: rewards_history: {len(agent.episode_rewards_history)} эпизодов")
    print(f"DEBUG: Первые 3 награды: {agent.episode_rewards_history[:3]}")
    if agent.trajectories:
        print(f"DEBUG: Первая траектория: {len(agent.trajectories[0])} точек")
        print(f"DEBUG: Точки: {agent.trajectories[0][:3]}...")

def run_training_risk(eta=1.0):
    agent = RiskSensitiveAgent(eta=eta)
    env = agent.reset_env()
    
    target_eps = 15000  # Строго по методичке
    curr_eps = 0
    ep_reward = 0.0
    
    # Инициализация numba
    _ = step_environment_numba(0,0,1,0,0,0,0,0, agent.q_table, 0, OBSTACLES_FLAT, 1, 123, 100.0, True)
    _ = update_u_numba(agent.u_table, eta, 0,0,0,0,0,0, 0,0,0,0, True, 0.99, 0.5)
    print(f"Старт обучения риск-чувствительного агента (η={eta})")
    
    start_time = time.time()
    
    while curr_eps < target_eps:
        if env['done']:
            agent.ep_count += 1
            if env['success']: agent.successes += 1
            else: 
                agent.fails += 1
                if env['rc'] == 2: agent.fail_bat += 1
                elif env['rc'] == 3: agent.fail_steps += 1

            agent.episode_rewards_history.append(ep_reward)
            agent.episode_steps_history.append(env['step'])
            agent.episode_success_history.append(1.0 if env['success'] else 0.0)
            agent.episode_final_battery_history.append(env['bat'])
            agent.episode_collisions_history.append(agent.current_episode_collisions)
            
            # Сохраняем траекторию (последние 10 успешных)
            if env['success'] and len(agent.trajectories) < 10:
                agent.trajectories.append(list(env['traj']))
            
            curr_eps += 1
            
            if curr_eps % 500 == 0:
                avg_r = sum(agent.episode_rewards_history)/len(agent.episode_rewards_history)
                elapsed = time.time() - start_time
                eps_per_sec = curr_eps / elapsed if elapsed > 0 else 0
                success_rate = 100 * agent.successes / curr_eps
                print(f"Ep: {curr_eps}/{target_eps} | Succ: {agent.successes} ({success_rate:.2f}%) | BatFail: {agent.fail_bat} | StepFail: {agent.fail_steps} | AvgR: {avg_r:.1f} | Speed: {eps_per_sec:.1f} ep/s")
                u_min = np.min(agent.u_table)
                u_max = np.max(agent.u_table)
                q_min = np.min(agent.q_table)
                q_max = np.max(agent.q_table)
                print(f"  U range: [{u_min:.2e}, {u_max:.2e}] | Q range: [{q_min:.2f}, {q_max:.2f}]")
            env = agent.reset_env()
            ep_reward = 0.0
        else:
            # Получаем Q-значения для выбора действия (argmax в Q-пространстве)
            bx, by, bb, bv = get_state_index_numba(env['x'], env['y'], env['bat'], env['v_idx'])
            q_vals = agent.get_all_q(bx, by, bb, bv)
            
            # ε-greedy в Q-пространстве (уравнение 22)
            if random.random() < agent.epsilon:
                action_idx = random.randint(0, NUM_ACTIONS - 1)
            else:
                action_idx = np.argmax(q_vals)
            
            # Шаг среды (используем q_table для совместимости с numba)
            res = step_environment_numba(
                env['x'], env['y'], env['bat'], env['step'],
                env['wx'], env['wy'], env['wt'], env['v_idx'],
                agent.q_table, agent.epsilon, OBSTACLES_FLAT, NUM_OBSTACLES, agent.seed,
                env['dist_sq'], True
            )
            
            nx, ny, nb, ns, nwx, nwy, nwt, ndone, nsuc, nrc, reward, na, \
            nbx, nby, nbb, nbv, cbx, cby, cbb, cbv, ndx, ndy, nvidx, nseed, new_dist_sq = res
            
            speed_used = ACTION_SPEEDS[na % NUM_ACTION_SPEEDS]
            if speed_used > 0.01 and abs(ndx) < 0.001 and abs(ndy) < 0.001:
                agent.current_episode_collisions += 1

            # Обновление U-таблицы (уравнения 19-21)
            update_u_numba(
                agent.u_table, agent.eta,
                cbx, cby, cbb, cbv, na, reward,
                nbx, nby, nbb, nbv, ndone, agent.gamma, agent.alpha
            )
            
            # Синхронизация Q-таблицы для политики
            for a in range(NUM_ACTIONS):
                agent.q_table[cbx, cby, cbb, cbv, a] = agent.get_q_from_u(cbx, cby, cbb, cbv, a)
            
            env['x'], env['y'], env['bat'], env['step'] = nx, ny, nb, ns
            env['wx'], env['wy'], env['wt'] = nwx, nwy, nwt
            env['dist_sq'] = new_dist_sq
            env['done'], env['success'], env['rc'] = ndone, nsuc, nrc
            env['dx'], env['dy'], env['v_idx'], env['a_idx'] = ndx, ndy, nvidx, na
            agent.seed = nseed
            ep_reward += reward

            env['traj'].append((nx, ny))
        
        if agent.epsilon > EPSILON_MIN:
            agent.epsilon *= EPSILON_DECAY

    total_time = time.time() - start_time
    print(f"\nTraining finished! Total time: {total_time:.2f}s")
    print(f"Total Successes: {agent.successes} / {target_eps} ({100*agent.successes/target_eps:.2f}%)")
    history = {
        'rewards_history': agent.episode_rewards_history,
        'steps_history': agent.episode_steps_history,
        'success_history': agent.episode_success_history,
        'final_battery_history': agent.episode_final_battery_history,
        'collisions_history': agent.episode_collisions_history,
        'trajectories': agent.trajectories
    }
    
    history_path = agent.get_file_path().replace('.pkl', '_history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"Training history saved to {history_path}")
    agent.save()

# ================= TESTING LOOP =================

def run_testing(agent_type="rational", eta=None):
    # 1. Инициализация
    if PT_MODE:
        agent_type = "pt"
    elif RISK_MODE:
        agent_type = "risk"
        eta = RISK_ETA
    ui_data, env, agent, clock = _init_ui(agent_type=agent_type, eta=eta, current_fps=60)
    
    running = True
    sim_run = False
    manual_step_mode = False
    
    # Флаг, чтобы сделать шаг только один раз за кадр при ручном режиме
    step_executed_this_frame = False 

    while running:
        # ВАЖНО: FPS берется строго из ui_data, который меняется в событиях
        clock.tick(ui_data['current_fps'])
        
        step_executed_this_frame = False # Сброс флага начала кадра

        # 2. Обработка событий
        # Возвращает обновленные флаги и запросы
        action_request = _handle_events(ui_data, env, agent, sim_run, manual_step_mode)
        
        if action_request.get('quit'):
            running = False
            continue

        # === СМЕНА РЕЖИМА ===
        mode_change = action_request.get('change_mode')
        if mode_change:
            new_type = mode_change['agent_type']
            new_eta = mode_change['eta']
            
            print(f"\n{'='*50}")
            print(f"СМЕНА РЕЖИМА: {new_type}" + (f" (η={new_eta})" if new_eta else ""))
            print(f"{'='*50}")

            old_display = ui_data['display']
            saved_fps = ui_data['current_fps']
            
            # Пересоздаём UI с новым агентом
            ui_data, env, agent, clock = _init_ui(new_type, new_eta, reuse_display=old_display, current_fps=saved_fps)
            sim_run = False
            manual_step_mode = False
            continue
        
        # Обновляем глобальные флаги состояния из запроса
        sim_run = action_request.get('sim_run', sim_run)
        manual_step_mode = action_request.get('manual_step_mode', manual_step_mode)
        
        if action_request.get('reset_env'):
            env = agent.reset_env()
            sim_run = False
            manual_step_mode = False
            continue # Пропускаем шаг в этом кадре после сброса

        # 3. Логика симуляции
        # Шаг делаем ТОЛЬКО если эпизод не закончен
        if not env['done']:
            should_step = False
            
            # Авто-режим
            if sim_run:
                should_step = True
            
            # Ручной режим (По шагам)
            elif manual_step_mode and action_request.get('step_requested'):
                # step_requested ставится в True только в момент нажатия кнопки
                should_step = True
            
            if should_step and not step_executed_this_frame:
                _update_simulation(env, agent)
                step_executed_this_frame = True # Блокируем повторный шаг в этом кадре
        else:
            # Если эпизод закончен, принудительно останавливаем симуляцию визуально
            if sim_run:
                # Можно оставить sim_run=True, но агент не двигается, так как env['done']=True
                pass 

        # 4. Отрисовка
        ui_data['display'].fill((255, 255, 255))
        _draw_interface(ui_data, env, agent, sim_run, manual_step_mode)
        _draw_map(ui_data, env)
        _draw_mode_buttons(ui_data)
        
        pygame.display.flip()

    pygame.quit()

def run_batch_test(agent_type="rational", num_episodes=300, eta=None):
    """
    Пакетное тестирование: 300 эпизодов при ε=0.005
    """
    print(f"\n{'='*60}")
    print(f"Тестирование: {agent_type} агент")
    print(f"Эпизоды: {num_episodes}, e=0.005")
    print(f"{'='*60}")
    
    if agent_type == "risk" and eta is not None:
        agent = RiskSensitiveAgent(eta=eta)
    else:
        agent = Agent(agent_type=agent_type)
    
    if not agent.load():
        print(f"Нет обученной модели {agent_type}! Сначала обучите.")
        return None
    
    agent.epsilon = 0.005
    
    # Результаты
    results = {
        'total_episodes': num_episodes,
        'successes': 0,
        'battery_fails': 0,
        'step_fails': 0,
        'collision_count': 0,
        'success_times': [],
        'success_energy': [],
        'final_batteries': [],
        'episode_rewards': []
    }
    
    for ep in range(num_episodes):
        env = agent.reset_env()
        ep_reward = 0.0
        ep_collisions = 0
        
        while not env['done']:
            res = step_environment_numba(
                env['x'], env['y'], env['bat'], env['step'],
                env['wx'], env['wy'], env['wt'], env['v_idx'],
                agent.q_table, agent.epsilon, OBSTACLES_FLAT, NUM_OBSTACLES, agent.seed,
                env['dist_sq'], False
            )
            
            nx, ny, nb, ns, nwx, nwy, nwt, ndone, nsuc, nrc, nr, na, \
            nbx, nby, nbb, nbv, bx, by, bb, bv, ndx, ndy, nvidx, nseed, new_dist_sq = res
            
            # Подсчёт коллизий
            speed_used = ACTION_SPEEDS[na % NUM_ACTION_SPEEDS]
            if speed_used > 0.01 and abs(ndx) < 0.001 and abs(ndy) < 0.001:
                ep_collisions += 1
            
            # Обновление среды
            env['x'], env['y'], env['bat'], env['step'] = nx, ny, nb, ns
            env['wx'], env['wy'], env['wt'] = nwx, nwy, nwt
            env['dist_sq'] = new_dist_sq
            env['done'], env['success'], env['rc'] = ndone, nsuc, nrc
            env['dx'], env['dy'], env['v_idx'], env['a_idx'] = ndx, ndy, nvidx, na
            agent.seed = nseed
            ep_reward += nr
        
        # Сбор результатов эпизода
        results['episode_rewards'].append(ep_reward)
        results['final_batteries'].append(env['bat'])
        
        if env['success']:
            results['successes'] += 1
            results['success_times'].append(env['step'])
            results['success_energy'].append(1.0 - env['bat'])  # расход = 1 - финальный
        elif env['rc'] == 2:
            results['battery_fails'] += 1
        elif env['rc'] == 3:
            results['step_fails'] += 1
        
        if ep_collisions > 0:
            results['collision_count'] += 1
    
    # Вывод метрик
    success_rate = 100.0 * results['successes'] / num_episodes
    avg_time = np.mean(results['success_times']) if results['success_times'] else 0
    avg_energy = np.mean(results['success_energy']) if results['success_energy'] else 0
    collision_rate = 100.0 * results['collision_count'] / num_episodes
    mean_reward = np.mean(results['episode_rewards'])
    
    print(f"\nРезультаты для {agent_type}:")
    print(f"  Успех:            {success_rate:.2f}%")
    print(f"  Среднее время:    {avg_time:.1f} шагов")
    print(f"  Средний расход:   {avg_energy:.4f}")
    print(f"  Коллизии:         {collision_rate:.2f}%")
    print(f"  Провал батареи:   {results['battery_fails']}")
    print(f"  Провал времени:   {results['step_fails']}")
    print(f"  Средняя награда:  {mean_reward:.1f}")
    
    # ИСПРАВЛЕНИЕ: добавляем mean_reward в results
    results['mean_reward'] = mean_reward
    print(f"DEBUG {agent_type}: success_times = {len(results['success_times'])}")
    
    return results

def compare_agents(risk_etas=[0.5, 1.0, 2.0]):
    """
    Сравнение всех агентов с t-test и визуализациями.
    risk_etas: список η для риск-чувствительных агентов (по умолчанию {0.5, 1.0, 2.0} из методички)
    """    
    print("\n" + "="*70)
    print("AGENT COMPARISON PROTOCOL")
    print("="*70)
    
    # Словарь для хранения всех данных: ключ = имя агента для отображения
    results_dict = {}
    
    # === 1. Рациональный агент ===
    print("\n>>> Testing RATIONAL agent")
    results_rational = run_batch_test("rational", 300)
    history_rational = load_training_history("rational")
    if results_rational:
        results_dict['rational'] = {
            'test_results': results_rational,
            'history': history_rational,
            'label': 'Rational',
            'color': '#1f77b4',  # синий
            'linestyle': '-'
        }
    
    # === 2. PT-агент ===
    print("\n>>> Testing PROSPECT THEORY agent")
    results_pt = run_batch_test("pt", 300)
    history_pt = load_training_history("pt")
    if results_pt:
        results_dict['pt'] = {
            'test_results': results_pt,
            'history': history_pt,
            'label': 'Prospect Theory',
            'color': '#2ca02c',  # зелёный
            'linestyle': '-'
        }
    
    # === 3. Риск-чувствительные агенты (несколько η) ===
    for eta in risk_etas:
        print(f"\n>>> Testing RISK-SENSITIVE agent (η={eta})")
        results_risk = run_batch_test("risk", 300, eta=eta)
        history_risk = load_training_history("risk", eta=eta)
        key = f'risk_eta{eta}'
        if results_risk:
            results_dict[key] = {
                'test_results': results_risk,
                'history': history_risk,
                'label': f'Risk-Sensitive (η={eta})',
                'color': '#d62728' if eta == 1.0 else ('#ff7f0e' if eta == 0.5 else '#9467bd'),
                'linestyle': '--' if eta != 1.0 else '-'
            }
    
    if len(results_dict) < 2:
        print("ERROR: Need at least 2 agents for comparison!")
        return
    
    # === СТАТИСТИКА: t-test ===
    print("\n" + "="*70)
    print("STATISTICAL ANALYSIS (t-test, p < 0.05)")
    print("="*70)
    
    agent_keys = list(results_dict.keys())
    
    for i in range(len(agent_keys)):
        for j in range(i+1, len(agent_keys)):
            key1, key2 = agent_keys[i], agent_keys[j]
            data1 = results_dict[key1]['test_results']
            data2 = results_dict[key2]['test_results']
            
            # t-test по времени успеха
            times1 = data1.get('success_times', [])
            times2 = data2.get('success_times', [])
            
            if times1 and times2:
                t_stat, p_value = stats.ttest_ind(times1, times2)
                significant = p_value < 0.05
                print(f"\n{results_dict[key1]['label']} vs {results_dict[key2]['label']}")
                print(f"  Metric: Time to Success")
                print(f"  t = {t_stat:.3f}, p = {p_value:.4f}")
                print(f"  Significant: {'YES' if significant else 'NO'}")
            
            # t-test по расходу энергии
            energy1 = data1.get('success_energy', [])
            energy2 = data2.get('success_energy', [])
            
            if energy1 and energy2:
                t_stat, p_value = stats.ttest_ind(energy1, energy2)
                significant = p_value < 0.05
                print(f"  Metric: Energy Consumption")
                print(f"  t = {t_stat:.3f}, p = {p_value:.4f}")
                print(f"  Significant: {'YES' if significant else 'NO'}")
    
    # === ВИЗУАЛИЗАЦИИ ===
    print("\n" + "="*70)
    print("GENERATING PLOTS")
    print("="*70)
    
    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
    
    plot_all(results_dict, output_dir)
    
    print(f"\n{'='*70}")
    print(f"All plots saved to ./{output_dir}/")
    print(f"{'='*70}")

def load_training_history(agent_type, eta=None):
    """Загрузка истории обучения из pickle"""
    if agent_type == "risk" and eta is not None:
        path = f"u_table_risk_eta{eta}_history.pkl"
    elif agent_type == "pt":
        path = "q_table_pt_history.pkl"
    else:
        path = "q_table_rational_history.pkl"
    
    if os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                history = pickle.load(f)
            print(f"  Loaded history: {path} ({len(history.get('rewards_history', []))} episodes)")
            return history
        except Exception as e:
            print(f"  Warning: Could not load {path}: {e}")
    else:
        print(f"  Warning: No history file {path}")
    
    return {
        'rewards_history': [],
        'steps_history': [],
        'success_history': [],
        'final_battery_history': [],
        'collisions_history': [],
        'trajectories': []
    }

def plot_all(results_dict, output_dir):
    """Построение всех графиков для отчёта — отдельно для каждого режима"""
    os.makedirs(output_dir, exist_ok=True)
    
    # === 1. Кривые обучения — ОТДЕЛЬНО для каждого агента ===
    print("  График: Кривые обучения (отдельно)...")
    window = 150
    
    for key, data in results_dict.items():
        plt.figure(figsize=(10, 6))
        rewards = data['history'].get('rewards_history', [])
        
        if len(rewards) >= window:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            episodes = range(window, len(rewards) + 1)
            plt.plot(episodes, smoothed, color=data['color'], linewidth=2)
            plt.xlabel('Эпизод', fontsize=12)
            plt.ylabel(f'Средняя награда (окно={window})', fontsize=12)
            plt.title(f'Кривая обучения — {data["label"]}', fontsize=14)
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'Недостаточно данных для сглаживания', 
                    ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
            plt.title(f'Кривая обучения — {data["label"]}', fontsize=14)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/01_learning_curve_{key}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # === 2. CDF времени успеха — ОБЩИЙ график ===
    print("  График: CDF времени успеха...")
    plt.figure(figsize=(10, 6))
    
    for key, data in results_dict.items():
        test_data = data['test_results']
        success_times = test_data.get('success_times', [])
        if success_times:
            sorted_times = np.sort(success_times)
            cdf = np.arange(1, len(sorted_times) + 1) / len(sorted_times)
            plt.plot(sorted_times, cdf, color=data['color'],
                    linestyle=data['linestyle'], linewidth=2,
                    label=f"{data['label']} (n={len(sorted_times)})")
    
    plt.xlabel('Время до успеха (шаги)', fontsize=12)
    plt.ylabel('CDF', fontsize=12)
    plt.title('Распределение времени успеха', fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_cdf_success_time.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # === 3. Распределение финального заряда — ОТДЕЛЬНО ===
    print("  График: Распределение финального заряда (отдельно)...")
    
    for key, data in results_dict.items():
        plt.figure(figsize=(8, 6))
        batteries = data['history'].get('final_battery_history', [])
        
        if batteries:
            plt.hist(batteries, bins=30, color=data['color'], alpha=0.7, edgecolor='black')
            plt.axvline(np.mean(batteries), color='red', linestyle='--', linewidth=2,
                       label=f'Среднее: {np.mean(batteries):.3f}')
            plt.axvline(0.90, color='green', linestyle=':', linewidth=2,
                       label='Порог успеха (0.90)')
            plt.xlabel('Финальный заряд батареи', fontsize=12)
            plt.ylabel('Частота', fontsize=12)
            plt.title(f'Распределение финального заряда — {data["label"]}', fontsize=14)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'Нет данных', ha='center', va='center', fontsize=14)
            plt.title(f'Распределение финального заряда — {data["label"]}', fontsize=14)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/03_battery_dist_{key}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # === 4. ТРАЕКТОРИИ — ОДНА КАРТИНКА НА РЕЖИМ, ВСЕ ТОЧКИ СОЕДИНЕНЫ ЛИНИЕЙ ===
    print("  График: Траектории (по 4 на режим, все точки линией)...")
    
    for key, data in results_dict.items():
        fig, axes = plt.subplots(2, 2, figsize=(14, 14))
        axes = axes.flatten()
        
        # Берём до 4 траекторий (успешных или любых)
        trajectories = data['history'].get('trajectories', [])
        # Если меньше 4, дублируем последнюю или оставляем пустые
        while len(trajectories) < 4:
            if trajectories:
                trajectories.append(trajectories[-1])  # дублируем последнюю
            else:
                break
        
        for idx in range(4):
            ax = axes[idx]
            ax.set_xlim(-1, WORLD_W + 1)
            ax.set_ylim(-1, WORLD_H + 1)
            ax.set_aspect('equal')
            ax.set_xlabel('X (м)', fontsize=11)
            ax.set_ylabel('Y (м)', fontsize=11)
            
            # Препятствия
            for i in range(NUM_OBSTACLES):
                idx_obs = i * 4
                x1, y1, x2, y2 = (OBSTACLES_FLAT[idx_obs], OBSTACLES_FLAT[idx_obs+1],
                                 OBSTACLES_FLAT[idx_obs+2], OBSTACLES_FLAT[idx_obs+3])
                ax.add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1,
                                          facecolor='#555555', edgecolor='black',
                                          alpha=0.8, linewidth=1.5))
            
            # Станция зарядки
            station = plt.Circle((TARGET_X, TARGET_Y), TARGET_R,
                                facecolor='#90EE90', edgecolor='#006400',
                                alpha=0.7, linewidth=2)
            ax.add_patch(station)
            ax.plot(TARGET_X, TARGET_Y, 'g+', markersize=12, markeredgewidth=2,
                   label='Станция зарядки')
            
            # Зона старта (прямоугольник)
            ax.add_patch(plt.Rectangle((START_LIMIT_X[0], START_LIMIT_Y[0]),
                                      START_LIMIT_X[1]-START_LIMIT_X[0],
                                      START_LIMIT_Y[1]-START_LIMIT_Y[0],
                                      facecolor='none', edgecolor='blue',
                                      linestyle='--', alpha=0.6, linewidth=1.5))
            
            # Средняя позиция старта
            ax.plot(START_MEAN_X, START_MEAN_Y, 'b+', markersize=10,
                   markeredgewidth=2, label='Средний старт')
            
            # Траектория — ВСЕ ТОЧКИ СОЕДИНЕНЫ ЛИНИЕЙ
            if idx < len(trajectories) and trajectories[idx]:
                traj = trajectories[idx]
                
                if len(traj) > 1:
                    # ВСЕ точки траектории
                    xs = [p[0] for p in traj]
                    ys = [p[1] for p in traj]
                    
                    # Соединяем линией ВСЕ точки
                    ax.plot(xs, ys, color=data['color'], linewidth=2,
                           alpha=0.9, label='Траектория')
                    
                    # Старт (зелёный круг)
                    ax.plot(xs[0], ys[0], 'go', markersize=10,
                           markeredgecolor='darkgreen', markeredgewidth=2,
                           label='Старт', zorder=5)
                    
                    # Финиш (красный крест)
                    ax.plot(xs[-1], ys[-1], 'rx', markersize=12,
                           markeredgewidth=3, label='Финиш', zorder=5)
                    
                    # Направление движения — стрелки каждые N шагов
                    step_arrows = max(1, len(xs) // 8)  # ~8 стрелок на траекторию
                    for i in range(0, len(xs)-1, step_arrows):
                        dx = xs[i+1] - xs[i]
                        dy = ys[i+1] - ys[i]
                        if abs(dx) > 0.01 or abs(dy) > 0.01:
                            ax.annotate('', xy=(xs[i+1], ys[i+1]),
                                       xytext=(xs[i], ys[i]),
                                       arrowprops=dict(arrowstyle='->',
                                                      color='darkred',
                                                      lw=1.2, alpha=0.6))
                    
                    ax.set_title(f'Траектория {idx+1} ({len(traj)} точек)', fontsize=12)
                else:
                    ax.text(0.5, 0.5, 'Траектория из 1 точки', 
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'Траектория {idx+1}', fontsize=12)
            else:
                ax.text(0.5, 0.5, 'Нет данных о траектории',
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=12)
                ax.set_title(f'Траектория {idx+1} (нет данных)', fontsize=12)
            
            ax.grid(True, alpha=0.3)
            if idx == 0:
                ax.legend(fontsize=9, loc='upper left', framealpha=0.9)
        
        plt.suptitle(f'Примеры траекторий — {data["label"]}', fontsize=16, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(f'{output_dir}/05_trajectories_{key}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # === 5. Сводная таблица метрик ===
    print("  График: Таблица метрик...")
    fig, ax = plt.subplots(figsize=(14, 2 + 0.6 * len(results_dict)))
    ax.axis('tight')
    ax.axis('off')
    
    headers = ['Агент', 'Успех %', 'Среднее время\n(шаги)', 'Средний расход\nэнергии',
               'Коллизии %', 'Провалов\n(батарея)', 'Провалов\n(время)', 'Средняя награда']
    table_data = []
    
    for key, data in results_dict.items():
        test = data['test_results']
        total = test.get('total_episodes', 300)
        successes = test.get('successes', 0)
        success_times = test.get('success_times', [])
        success_energy = test.get('success_energy', [])
        
        battery_fails = test.get('battery_fails', 0)
        step_fails = test.get('step_fails', 0)
        mean_reward = test.get('mean_reward', 0)
        
        row = [
            data['label'],
            f"{100*successes/total:.1f}%" if total > 0 else "N/A",
            f"{np.mean(success_times):.1f}±{np.std(success_times):.1f}" if success_times else "N/A",
            f"{np.mean(success_energy):.4f}" if success_energy else "N/A",
            f"{100*test.get('collision_count', 0)/total:.1f}%" if total > 0 else "N/A",
            str(battery_fails),
            str(step_fails),
            f"{mean_reward:.1f}"
        ]
        table_data.append(row)
    
    table = ax.table(cellText=table_data, colLabels=headers, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.2)
    
    for i, key in enumerate(results_dict.keys()):
        for j in range(len(headers)):
            table[(i+1, j)].set_facecolor(results_dict[key]['color'])
            table[(i+1, j)].set_alpha(0.15)
    
    for j in range(len(headers)):
        table[(0, j)].set_text_props(fontweight='bold')
        table[(0, j)].set_facecolor('#dddddd')
    
    plt.title('Сравнение агентов (300 тестовых эпизодов, ε=0.005)',
             fontsize=14, pad=20, fontweight='bold')
    plt.savefig(f'{output_dir}/06_metrics_table.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # === 6. Сравнение η для риск-агентов ===
    risk_keys = [k for k in results_dict.keys() if k.startswith('risk')]
    if len(risk_keys) > 1:
        print("  График: Сравнение параметра η...")
        
        etas = []
        success_rates = []
        avg_times = []
        
        for key in risk_keys:
            test = results_dict[key]['test_results']
            eta_val = float(key.replace('risk_eta', ''))
            etas.append(eta_val)
            total = test.get('total_episodes', 300)
            success_rates.append(100 * test.get('successes', 0) / total)
            times = test.get('success_times', [])
            avg_times.append(np.mean(times) if times else 0)
        
        fig, ax1 = plt.subplots(figsize=(8, 6))
        
        color1 = '#d62728'
        ax1.set_xlabel('Параметр риск-аверсии η', fontsize=12)
        ax1.set_ylabel('Успех (%)', color=color1, fontsize=12)
        ax1.plot(etas, success_rates, 'o-', color=color1, linewidth=2, markersize=10)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(True, alpha=0.3)
        
        ax2 = ax1.twinx()
        color2 = '#ff7f0e'
        ax2.set_ylabel('Среднее время до успеха (шаги)', color=color2, fontsize=12)
        ax2.plot(etas, avg_times, 's--', color=color2, linewidth=2, markersize=10)
        ax2.tick_params(axis='y', labelcolor=color2)
        
        plt.title('Влияние параметра η на риск-чувствительного агента', fontsize=14)
        fig.legend(['Успех (%)', 'Время (шаги)'], loc='upper right', bbox_to_anchor=(0.85, 0.85))
        plt.tight_layout()
        plt.savefig(f'{output_dir}/07_eta_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"  Готово! Все графики сохранены в ./{output_dir}/")

def _handle_events(ui_data, env, agent, sim_run, manual_step_mode):
    """Обработка ввода. Возвращает словарь с запрошенными действиями."""
    actions = {
        'quit': False, 
        'sim_run': sim_run, 
        'manual_step_mode': manual_step_mode, 
        'step_requested': False, 
        'reset_env': False,
        'change_mode': None
    }
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            actions['quit'] = True
            return actions
        
        if event.type == pygame.MOUSEBUTTONDOWN:
            p = event.pos

            for btn in ui_data['mode_btns']:
                if btn['rect'].collidepoint(p):
                    actions['change_mode'] = {
                        'agent_type': btn['type'],
                        'eta': btn['eta']
                    }
                    return actions
            
            # 1. Проверка ползунка FPS
            if ui_data['slider_rect'].collidepoint(p):
                ui_data['dragging_slider'] = True
                continue # Выходим, чтобы не сработали кнопки под мышкой
            
            # 2. Проверка кнопок
            for b in ui_data['left_btns']:
                if b['rect'].collidepoint(p):
                    if b['name'] == "Старт":
                        if env['done']:
                            actions['reset_env'] = True
                        else:
                            actions['sim_run'] = True
                            actions['manual_step_mode'] = False
                    
                    elif b['name'] == "Стоп":
                        actions['sim_run'] = False
                        actions['manual_step_mode'] = False
                    
                    elif b['name'] == "Сброс":
                        actions['reset_env'] = True
                        actions['sim_run'] = False
                        actions['manual_step_mode'] = False
                    
                    elif b['name'] == "По шагам":
                        actions['sim_run'] = False
                        actions['manual_step_mode'] = True
                        if env['done']:
                            actions['reset_env'] = True
                        else:
                            # ЗАПРОС ШАГА: срабатывает только один раз при клике
                            actions['step_requested'] = True
                    
                    elif b['name'] == "Выход":
                        actions['quit'] = True
                    break
        
        if event.type == pygame.MOUSEBUTTONUP:
            ui_data['dragging_slider'] = False
        
        if event.type == pygame.MOUSEMOTION:
            if ui_data['dragging_slider']:
                mx, _ = event.pos
                min_x = ui_data['slider_rect'].left
                max_x = ui_data['slider_rect'].right
                
                # Ограничиваем движение ручки
                new_knob_x = max(min_x, min(max_x, mx))
                ui_data['slider_knob_x'] = new_knob_x
                
                # Пересчитываем FPS
                ratio = (new_knob_x - min_x) / (max_x - min_x)
                # От 1 до 60 FPS
                new_fps = int(1 + ratio * 59.0)
                ui_data['current_fps'] = new_fps
                
    return actions

def _update_simulation(env, agent):
    """Выполняет ОДИН шаг среды и обновляет состояние env"""
    # Вызов оптимизированной функции
    res = step_environment_numba(
        env['x'], env['y'], env['bat'], env['step'],
        env['wx'], env['wy'], env['wt'], env['v_idx'],
        agent.q_table, 0.005, OBSTACLES_FLAT, NUM_OBSTACLES, agent.seed,
        env['dist_sq'], False # is_training=False
    )
    
    # Распаковка результатов
    nx, ny, nb, ns, nwx, nwy, nwt, ndone, nsuc, nrc, nr, na, \
    nbx, nby, nbb, nbv, cbx, cby, cbb, cbv, ndx, ndy, nvidx, nseed, new_dist_sq = res
    
    # Применение изменений
    env['x'] = nx
    env['y'] = ny
    env['bat'] = nb
    env['step'] = ns
    env['wx'] = nwx
    env['wy'] = nwy
    env['wt'] = nwt
    env['dist_sq'] = new_dist_sq
    env['done'] = ndone
    env['success'] = nsuc
    env['rc'] = nrc
    env['dx'] = ndx
    env['dy'] = ndy
    env['v_idx'] = nvidx
    env['a_idx'] = na
    env['ep_reward'] += nr
    agent.seed = nseed
    
    # Сохранение траектории
    if len(env['traj']) < 500:
        env['traj'].append((nx, ny))

def _init_ui(agent_type="rational", eta=None, reuse_display=None, current_fps=None):
    """Инициализация окна, шрифтов, кнопок и переменных"""
    if not pygame.get_init():
        pygame.init()
    
    # Константы геометрии
    CELL_SCALE = 40
    map_pixel_width = int(WORLD_W * CELL_SCALE)
    map_pixel_height = int(WORLD_H * CELL_SCALE)
    
    btn_w, btn_h = 110, 36
    pad_x, pad_y = 15, 15
    gap = 8
    left_panel_w = 340
    margin = 15
    
    win_w = left_panel_w + map_pixel_width + margin * 2
    win_h = min(map_pixel_height + 50, 750) # Чуть больше места под статистику
    
    if reuse_display is not None:
        display = reuse_display
    else:
        display = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("RL Drone - Testing Mode")
    
    font_ui = pygame.font.SysFont('Arial', 13, bold=True)
    font_small = pygame.font.SysFont('Arial', 11, bold=True)
    
    map_off_x = left_panel_w + margin
    map_off_y = 15
    
    # Ползунок FPS
    slider_rect = pygame.Rect(pad_x + 50, pad_y, 200, 12)
    # slider_knob_x = slider_rect.right
    if current_fps is not None:
        current_fps = max(1, min(60, current_fps))
        ratio = (current_fps - 1) / 59.0
        slider_knob_x = slider_rect.left + ratio * slider_rect.width
    else:
        slider_knob_x = slider_rect.right  
        current_fps = 60
    
    # Кнопки
    left_btns = []
    names_l = ["Старт", "Стоп", "Сброс", "По шагам"]
    for i, name in enumerate(names_l):
        r = pygame.Rect(pad_x, pad_y + 40 + i*(btn_h+gap), btn_w, btn_h) 
        surf = pygame.Surface((btn_w, btn_h))
        txt = font_ui.render(name, True, (0,0,0))
        left_btns.append({'rect': r, 'surf': surf, 'txt': txt, 'name': name})
    
    mode_btns = [
        {'name': 'Rational', 'type': 'rational', 'eta': None, 
         'color': COLOR_RATIONAL, 'active': agent_type == 'rational'},
        {'name': 'PT', 'type': 'pt', 'eta': None,
         'color': COLOR_PT, 'active': agent_type == 'pt'},
        {'name': 'Risk η=0.5', 'type': 'risk', 'eta': 0.5,
         'color': COLOR_RISK, 'active': agent_type == 'risk' and eta == 0.5},
        {'name': 'Risk η=1.0', 'type': 'risk', 'eta': 1.0,
         'color': COLOR_RISK, 'active': agent_type == 'risk' and eta == 1.0},
        {'name': 'Risk η=2.0', 'type': 'risk', 'eta': 2.0,
         'color': COLOR_RISK, 'active': agent_type == 'risk' and eta == 2.0},
    ]
    
    for i, btn in enumerate(mode_btns):
        r = pygame.Rect(pad_x + btn_w + 40, pad_y + 40 + i*(btn_h+gap), btn_w, btn_h)       
        btn['rect'] = r
    
    # Агент и среда
    if agent_type == "risk" and eta is not None:
        agent = RiskSensitiveAgent(eta=eta)
    else:
        agent = Agent(agent_type=agent_type)

    if not agent.load():
        print("Error: No model found. Run training first!")
        # Возвращаем заглушки, чтобы не упало, хотя дальше код не пойдет
        return {}
    
    agent.epsilon = 0.005
    env = agent.reset_env()
    clock = pygame.time.Clock()
    
    return {
        'display': display,
        'font_ui': font_ui,
        'font_small': font_small,
        'map_off_x': map_off_x,
        'map_off_y': map_off_y,
        'cell_scale': CELL_SCALE,
        'slider_rect': slider_rect,
        'slider_knob_x': slider_knob_x,
        'current_fps': current_fps,
        'left_btns': left_btns,
        'dragging_slider': False,
        'pad_x': pad_x,
        'mode_btns': mode_btns,  
        'current_agent_type': agent_type,  
        'current_eta': eta  
    }, env, agent, clock

def _draw_interface(ui_data, env, agent, sim_run, manual_step_mode):
    display = ui_data['display']
    font_ui = ui_data['font_ui']
    font_small = ui_data['font_small']
    pad_x = ui_data['pad_x']
    
    m_pos = pygame.mouse.get_pos()
    
    # 1. Кнопки
    for b in ui_data['left_btns']:
        col = (150, 255, 150) if b['name'] == "Старт" and sim_run else ((200, 200, 200) if b['rect'].collidepoint(m_pos) else (230, 230, 230))
        if b['name'] == "По шагам" and manual_step_mode:
            col = (200, 230, 255)
        
        b['surf'].fill(col)
        pygame.draw.rect(b['surf'], (0, 0, 0), (0, 0, b['surf'].get_width(), b['surf'].get_height()), 2)
        b['surf'].blit(b['txt'], b['txt'].get_rect(center=(b['surf'].get_width()/2, b['surf'].get_height()/2)))
        display.blit(b['surf'], b['rect'])
    
    # 2. Ползунок FPS
    pygame.draw.rect(display, (100, 100, 100), ui_data['slider_rect'])
    pygame.draw.circle(display, (50, 100, 200), (int(ui_data['slider_knob_x']), int(ui_data['slider_rect'].centery)), 8)
    lbl_fps = font_small.render(f"FPS: {ui_data['current_fps']}", True, (30, 30, 30))
    display.blit(lbl_fps, (ui_data['slider_rect'].centerx - 20, ui_data['slider_rect'].bottom + 5))
    
    # 3. Статистика
    sy = 280 # Начальная позиция Y для статистики
    status_text = "ГОТОВ"
    status_color = (30, 30, 30)
    
    if sim_run and not env['done']:
        status_text = "ПОЛЕТ"
        status_color = (0, 150, 0)
    elif env['done']:
        if env['success']:
            status_text = "УСПЕХ!"
            status_color = (0, 200, 0)
        else:
            reason = "Батарея" if env['rc'] == 2 else ("Время" if env['rc'] == 3 else "")
            status_text = f"ПРОВАЛ ({reason})"
            status_color = (200, 0, 0)

    stats_main = [
        ("Статус:", status_text),
        # ("Эпизоды (тренировка):", f"{agent.ep_count}"),
        ("Успехи:", f"{agent.successes}/{agent.ep_count}"),
        # ("Провалы:", f"{agent.fails}"),
        ("Заряд батареи:", f"{env['bat']:.4f}"),
        ("Шаг:", f"{env['step']}"),
        ("Награда эпизода:", f"{env['ep_reward']:.1f}")
    ]
    
    for lbl, val in stats_main:
        c = status_color if "Статус" in lbl else (30, 30, 30)
        if "Заряд" in lbl:
            try:
                battery_val = float(val.split(':')[1].strip())
                c = (200, 0, 0) if battery_val < 0.2 else (0, 100, 0)
            except (IndexError, ValueError):
                c = (30, 30, 30)
        if "УСПЕХ" in val: c = (0, 200, 0)
        if "ПРОВАЛ" in val: c = (200, 0, 0)
        
        display.blit(font_ui.render(lbl, True, (30, 30, 30)), (pad_x, sy))
        display.blit(font_ui.render(val, True, c), (pad_x + 170, sy))
        sy += 22
        
    sy += 10
    pygame.draw.line(display, (200, 200, 200), (pad_x, sy), (pad_x + 250, sy), 1)
    sy += 5
    display.blit(font_small.render("Параметры шага:", True, (100, 100, 100)), (pad_x, sy))
    sy += 18
    
    # Детали шага
    if env['done'] and env['a_idx'] == 0 and env['step'] == 0:
        theta_deg, v_val = 0.0, 0.0
    else:
        theta_deg = math.degrees(DIRECTIONS[env['a_idx'] // NUM_ACTION_SPEEDS])
        v_val = ACTION_SPEEDS[env['a_idx'] % NUM_ACTION_SPEEDS]
         
    step_details = [
        ("Скорость (v):", f"{v_val:.2f}"),
        ("Направление:", f"{theta_deg:.1f}°"),
        ("Итог (dx, dy):", f"({env['dx']:.4f}, {env['dy']:.4f})"),
        ("Ветер (wx, wy):", f"({env['wx']:.4f}, {env['wy']:.4f})")
    ]
    
    for lbl, val in step_details:
        display.blit(font_small.render(lbl, True, (50, 50, 50)), (pad_x, sy))
        display.blit(font_small.render(val, True, (30, 30, 30)), (pad_x + 170, sy))
        sy += 18

    if env['done']:
        msg = "Эпизод завершен. Нажмите 'Сброс' или 'Старт' для нового."
        display.blit(font_small.render(msg, True, (200, 0, 0)), (pad_x, sy + 10))

def _draw_map(ui_data, env):
    """Отрисовка игрового поля, агента и объектов"""
    display = ui_data['display']
    scale = ui_data['cell_scale']
    off_x = ui_data['map_off_x']
    off_y = ui_data['map_off_y']
    
    # Рамка и сетка
    map_w = int(WORLD_W * scale)
    map_h = int(WORLD_H * scale)
    pygame.draw.rect(display, (0, 0, 0), (off_x, off_y, map_w, map_h), 3)
    
    for x in range(int(WORLD_W) + 1):
        sx = off_x + x * scale
        pygame.draw.line(display, (220, 220, 220), (sx, off_y), (sx, off_y + map_h))
    for y in range(int(WORLD_H) + 1):
        sy_m = off_y + (WORLD_H - y) * scale
        pygame.draw.line(display, (220, 220, 220), (off_x, sy_m), (off_x + map_w, sy_m))
    
    # Препятствия
    for i in range(NUM_OBSTACLES):
        idx = i * 4
        x1, y1, x2, y2 = OBSTACLES_FLAT[idx], OBSTACLES_FLAT[idx+1], OBSTACLES_FLAT[idx+2], OBSTACLES_FLAT[idx+3]
        r = pygame.Rect(off_x + x1*scale, off_y + (WORLD_H-y2)*scale, 
                        (x2-x1)*scale, (y2-y1)*scale)
        pygame.draw.rect(display, (50, 50, 50), r)
        pygame.draw.rect(display, (0, 0, 0), r, 1)
    
    # Цель (станция зарядки)
    tx, ty = off_x + TARGET_X*scale, off_y + (WORLD_H-TARGET_Y)*scale
    tr = int(TARGET_R * scale)
    tsurf = pygame.Surface((tr*2, tr*2), pygame.SRCALPHA)
    pygame.draw.circle(tsurf, (0, 200, 0, 100), (tr, tr), tr)
    pygame.draw.circle(tsurf, (0, 100, 0), (tr, tr), tr, 2)
    display.blit(tsurf, (int(tx)-tr, int(ty)-tr))
    
    # Зона старта (среднее и 2 sigma)
    mx, my = off_x + START_MEAN_X*scale, off_y + (WORLD_H-START_MEAN_Y)*scale
    pygame.draw.circle(display, (0, 0, 255), (int(mx), int(my)), 4)
    pygame.draw.circle(display, (0, 100, 255), (int(mx), int(my)), int(2*START_SIGMA*scale), 2)
    
    # Прямоугольник ограничений старта
    tl_x, tl_y = off_x + START_LIMIT_X[0]*scale, off_y + (WORLD_H-START_LIMIT_Y[1])*scale
    br_x, br_y = off_x + START_LIMIT_X[1]*scale, off_y + (WORLD_H-START_LIMIT_Y[0])*scale
    limit_rect = pygame.Rect(tl_x, tl_y, br_x-tl_x, br_y-tl_y)
    pygame.draw.rect(display, (100, 100, 100), limit_rect, 2)
    
    # Траектория
    if len(env['traj']) > 1:
        pts = [(off_x+p[0]*scale, off_y+(WORLD_H-p[1])*scale) for p in env['traj']]
        pygame.draw.lines(display, (255, 100, 100), False, pts, 2)
    
    # Агент
    ax, ay = off_x + env['x']*scale, off_y + (WORLD_H-env['y'])*scale
    ar = int(0.3 * scale)
    pygame.draw.circle(display, (255, 50, 50), (int(ax), int(ay)), ar)
    pygame.draw.circle(display, (0, 0, 0), (int(ax), int(ay)), ar, 1)
    
    # Вектор скорости
    if abs(env['dx']) > 0.001 or abs(env['dy']) > 0.001:
        vl = math.sqrt((env['dx']*scale)**2 + (env['dy']*scale)**2)
        if vl > 1:
            ux, uy = (env['dx']*scale)/vl, -(env['dy']*scale)/vl
            ex, ey = ax + ux*(2*ar), ay + uy*(2*ar)
            pygame.draw.line(display, (255, 0, 0), (ax, ay), (ex, ey), 2)
            # Наконечник стрелки
            angle = math.atan2(ey-ay, ex-ax)
            alen = 6
            p1 = (ex - alen*math.cos(angle-math.pi/6), ey - alen*math.sin(angle-math.pi/6))
            p2 = (ex - alen*math.cos(angle+math.pi/6), ey - alen*math.sin(angle+math.pi/6))
            pygame.draw.polygon(display, (255, 0, 0), [(ex, ey), p1, p2])

def _draw_mode_buttons(ui_data):
    """Отрисовка кнопок выбора режима агента в левой панели."""
    display = ui_data['display']
    font_small = ui_data['font_small']
    m_pos = pygame.mouse.get_pos()
    
    for btn in ui_data['mode_btns']:
        rect = btn['rect']
        
        # Определяем цвет: активный режим — яркий, наведение — светлее, обычный — серый
        if btn['active']:
            base_color = btn['color']
            # Делаем активную кнопку ярче
            color = (
                min(255, base_color[0] + 40),
                min(255, base_color[1] + 40),
                min(255, base_color[2] + 40)
            )
            border_color = COLOR_ACTIVE  # Жёлтая рамка для активного
            border_width = 3
        elif rect.collidepoint(m_pos):
            base_color = btn['color']
            color = (
                min(255, base_color[0] + 80),
                min(255, base_color[1] + 80),
                min(255, base_color[2] + 80)
            )
            border_color = (100, 100, 100)
            border_width = 2
        else:
            base_color = btn['color']
            color = (
                int(base_color[0] * 0.6 + 100),
                int(base_color[1] * 0.6 + 100),
                int(base_color[2] * 0.6 + 100)
            )
            border_color = (150, 150, 150)
            border_width = 1
        
        # Рисуем фон кнопки
        pygame.draw.rect(display, color, rect)
        
        # Рамка
        pygame.draw.rect(display, border_color, rect, border_width)
        
        # Текст кнопки
        text_surface = font_small.render(btn['name'], True, (0, 0, 0))
        text_rect = text_surface.get_rect(center=rect.center)
        display.blit(text_surface, text_rect)
        
        # Индикатор активного режима — маленькая зелёная точка слева
        if btn['active']:
            indicator_color = (0, 200, 0)
            pygame.draw.circle(display, indicator_color, 
                             (rect.left + 8, rect.centery), 4)
            pygame.draw.circle(display, (0, 100, 0), 
                             (rect.left + 8, rect.centery), 4, 1)

if __name__ == "__main__":
    if MODE_TRAIN:
        if PT_MODE:
            print("Training Prospect Theory agent...")
            run_training(agent_type="pt")
        elif RISK_MODE:
            print(f"Training Risk-Sensitive agent (η={RISK_ETA})...")
            run_training_risk(eta=RISK_ETA)
        else:
            print("Training Rational agent...")
            run_training(agent_type="rational")
    
    elif "--batch-test" in sys.argv:
        compare_agents()
    
    else:
        run_testing()
