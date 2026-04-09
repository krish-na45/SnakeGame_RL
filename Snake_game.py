import random
import tkinter as tk
from collections import defaultdict

ACTIONS = [0, 1, 2]
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]
GRID_W = 10
GRID_H = 10
CELL = 40

class SnakeEnv:
    def __init__(self, w=GRID_W, h=GRID_H):
        self.w = w
        self.h = h
        self.reset()

    def reset(self):
        self.direction = 1
        self.snake = [(self.w // 2, self.h // 2)]
        self._spawn_food()
        self.score = 0
        self.steps = 0
        return self._state()

    def _spawn_food(self):
        while True:
            p = (random.randrange(self.w), random.randrange(self.h))
            if p not in self.snake:
                self.food = p
                return

    def _danger(self, direction):
        x, y = self.snake[0]
        dx, dy = DIRS[direction]
        nx, ny = x + dx, y + dy
        return nx < 0 or ny < 0 or nx >= self.w or ny >= self.h or (nx, ny) in self.snake[:-1]

    def _state(self):
        x, y = self.snake[0]
        fx, fy = self.food
        left_dir = (self.direction - 1) % 4
        right_dir = (self.direction + 1) % 4
        return (
            int(self._danger(self.direction)),
            int(self._danger(right_dir)),
            int(self._danger(left_dir)),
            int(fx < x), int(fx > x), int(fy < y), int(fy > y),
            self.direction,
        )

    def step(self, action):
        self.steps += 1
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4

        x, y = self.snake[0]
        dx, dy = DIRS[self.direction]
        new_head = (x + dx, y + dy)
        reward = -0.02

        if (
            new_head[0] < 0 or new_head[1] < 0 or
            new_head[0] >= self.w or new_head[1] >= self.h or
            new_head in self.snake[:-1]
        ):
            return self._state(), -1.0, True

        self.snake.insert(0, new_head)

        if new_head == self.food:
            self.score += 1
            reward = 1.0
            self._spawn_food()
        else:
            self.snake.pop()
            old_dist = abs(self.food[0] - x) + abs(self.food[1] - y)
            new_dist = abs(self.food[0] - new_head[0]) + abs(self.food[1] - new_head[1])
            reward += 0.05 if new_dist < old_dist else -0.05

        done = self.steps > 250
        return self._state(), reward, done

class SnakeRLApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Snake RL Agent - Tkinter GUI')
        self.root.geometry('820x520')
        self.root.configure(bg='#171614')
        self.env = SnakeEnv()
        self.q = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.episodes = 0
        self.running = False
        self.mode = 'RL'

        self.title = tk.Label(root, text='Snake Reinforcement Learning Agent', font=('Arial', 18, 'bold'), fg='white', bg='#171614')
        self.title.pack(pady=10)

        main = tk.Frame(root, bg='#171614')
        main.pack(fill='both', expand=True, padx=10, pady=10)

        self.canvas = tk.Canvas(main, width=GRID_W * CELL, height=GRID_H * CELL, bg='#0d0d0d', highlightthickness=1, highlightbackground='#555')
        self.canvas.grid(row=0, column=0, rowspan=8, padx=10, pady=10)

        self.score_var = tk.StringVar(value='Score: 0')
        self.episode_var = tk.StringVar(value='Episodes: 0')
        self.mode_var = tk.StringVar(value='Mode: RL')
        self.status_var = tk.StringVar(value='Status: Ready')

        info_style = {'font': ('Arial', 12, 'bold'), 'fg': 'white', 'bg': '#171614', 'anchor': 'w'}
        tk.Label(main, textvariable=self.score_var, **info_style).grid(row=0, column=1, sticky='ew', padx=10, pady=5)
        tk.Label(main, textvariable=self.episode_var, **info_style).grid(row=1, column=1, sticky='ew', padx=10, pady=5)
        tk.Label(main, textvariable=self.mode_var, **info_style).grid(row=2, column=1, sticky='ew', padx=10, pady=5)
        tk.Label(main, textvariable=self.status_var, font=('Arial', 11), fg='#cfcfcf', bg='#171614', justify='left', wraplength=300).grid(row=3, column=1, sticky='ew', padx=10, pady=5)

        tk.Button(main, text='Train 2000 Episodes', command=self.train_agent, width=24, bg='#01696f', fg='white', font=('Arial', 11, 'bold')).grid(row=4, column=1, padx=10, pady=8)
        tk.Button(main, text='Watch Agent', command=self.start_agent, width=24, bg='#3a6ea5', fg='white', font=('Arial', 11, 'bold')).grid(row=5, column=1, padx=10, pady=8)
        tk.Button(main, text='Manual Play', command=self.manual_mode, width=24, bg='#437a22', fg='white', font=('Arial', 11, 'bold')).grid(row=6, column=1, padx=10, pady=8)
        tk.Button(main, text='Reset Game', command=self.reset_game, width=24, bg='#a13544', fg='white', font=('Arial', 11, 'bold')).grid(row=7, column=1, padx=10, pady=8)

        help_text = (
            'Controls:\n'
            '- Train the Q-learning agent\n'
            '- Watch the trained agent play\n'
            '- Use arrow keys in Manual mode\n\n'
            'Rewards:\n'
            '+1 for food\n'
            '-1 for collision\n'
            'Small bonus for moving closer to food'
        )
        tk.Label(main, text=help_text, font=('Arial', 10), fg='#d0d0d0', bg='#1f1e1b', justify='left', padx=12, pady=12).grid(row=8, column=0, columnspan=2, sticky='ew', padx=10, pady=12)

        self.root.bind('<KeyPress>', self.on_key_press)
        self.draw()

    def update_labels(self):
        self.score_var.set(f'Score: {self.env.score}')
        self.episode_var.set(f'Episodes: {self.episodes}')
        self.mode_var.set(f'Mode: {self.mode}')

    def q_values(self, state):
        return self.q[state]

    def choose_action(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.choice(ACTIONS)
        vals = self.q_values(state)
        return max(range(3), key=lambda a: vals[a])

    def train_agent(self):
        self.running = False
        self.mode = 'Training'
        self.status_var.set('Status: Training agent, please wait...')
        self.root.update()

        alpha = 0.15
        gamma = 0.92
        epsilon = 1.0
        epsilon_min = 0.05
        epsilon_decay = 0.997
        train_episodes = 2000

        for _ in range(train_episodes):
            state = self.env.reset()
            done = False
            while not done:
                action = self.choose_action(state, epsilon)
                next_state, reward, done = self.env.step(action)
                best_next = max(self.q_values(next_state))
                self.q[state][action] += alpha * (reward + gamma * best_next - self.q[state][action])
                state = next_state
            epsilon = max(epsilon_min, epsilon * epsilon_decay)

        self.episodes += train_episodes
        self.env.reset()
        self.mode = 'RL'
        self.status_var.set('Status: Training complete. Click Watch Agent.')
        self.update_labels()
        self.draw()

    def start_agent(self):
        self.running = True
        self.mode = 'RL'
        self.status_var.set('Status: Agent is playing...')
        self.env.reset()
        self.update_labels()
        self.run_agent_loop()

    def run_agent_loop(self):
        if not self.running or self.mode != 'RL':
            return
        state = self.env._state()
        action = self.choose_action(state, 0.0)
        _, _, done = self.env.step(action)
        self.update_labels()
        self.draw()
        if done:
            self.env.reset()
        self.root.after(120, self.run_agent_loop)

    def manual_mode(self):
        self.running = False
        self.mode = 'Manual'
        self.env.reset()
        self.status_var.set('Status: Manual mode. Use arrow keys.')
        self.update_labels()
        self.draw()

    def reset_game(self):
        self.running = False
        self.env.reset()
        self.mode = 'RL'
        self.status_var.set('Status: Game reset.')
        self.update_labels()
        self.draw()

    def on_key_press(self, event):
        if self.mode != 'Manual':
            return
        key_map = {'Up': 0, 'Right': 1, 'Down': 2, 'Left': 3}
        if event.keysym not in key_map:
            return
        target_dir = key_map[event.keysym]
        diff = (target_dir - self.env.direction) % 4
        if diff == 1:
            action = 1
        elif diff == 3:
            action = 2
        elif diff == 0:
            action = 0
        else:
            return
        _, _, done = self.env.step(action)
        self.update_labels()
        self.draw()
        if done:
            self.status_var.set('Status: Crashed. Press Reset Game or Manual Play.')

    def draw(self):
        self.canvas.delete('all')
        for i in range(GRID_W):
            for j in range(GRID_H):
                x1, y1 = i * CELL, j * CELL
                x2, y2 = x1 + CELL, y1 + CELL
                self.canvas.create_rectangle(x1, y1, x2, y2, outline='#202020')

        fx, fy = self.env.food
        self.canvas.create_oval(fx * CELL + 10, fy * CELL + 10, fx * CELL + CELL - 10, fy * CELL + CELL - 10, fill='#ff8b61', outline='')

        for idx, (x, y) in enumerate(self.env.snake):
            color = '#7fc35a' if idx == 0 else '#4f98a3'
            self.canvas.create_rectangle(x * CELL + 4, y * CELL + 4, x * CELL + CELL - 4, y * CELL + CELL - 4, fill=color, outline='')

if __name__ == '__main__':
    root = tk.Tk()
    app = SnakeRLApp(root)
    root.mainloop()