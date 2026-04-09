# Snake Reinforcement Learning Agent

A Python-based Snake game where an agent learns to play using **reinforcement learning**, specifically **Q-learning**.

## Project Overview

This project demonstrates how a game-playing agent can improve its performance by learning from rewards and penalties.  
The agent observes the game state, takes actions, and updates its knowledge over time.  
It learns to eat food and avoid collisions with walls or its own body.

## Problem Statement

The objective is to develop an intelligent agent that can learn to play Snake automatically.  
The agent should observe the current state, select the best action, and improve through repeated trial and error.  
It must maximize reward by eating food while avoiding collisions.  
The system should become better over time without being manually programmed with fixed rules.

## Algorithm Used

- Reinforcement Learning
- Q-learning
- Epsilon-greedy exploration

## How It Works

- The environment provides the current state of the Snake game.
- The agent chooses one of three actions: move straight, turn left, or turn right.
- The agent receives rewards for good moves and penalties for bad moves.
- The Q-table is updated after every action.
- Over many episodes, the agent learns a better policy.

## Meaning of Episode

One **episode** means one complete game round.  
If the code trains for **2000 episodes**, the agent plays 2000 full games, resetting after each one.

## Reward Structure

- `+1` for eating food
- `-1` for crashing
- Small positive reward for moving closer to food
- Small negative reward for moving away

## Features

- Tkinter-based GUI
- Manual play mode
- Agent play mode
- Training button
- Score display
- Reset option

## Files

- `snake_rl_tkinter.py` — Main executable Python GUI file

## Requirements

- Python 3.x
- Tkinter (usually comes with Python)

## How to Run

```bash
python snake_rl_tkinter.py
```

## Viva Points

- **Q-learning** is a model-free reinforcement learning algorithm.
- **Episode** means one full game run.
- **State** represents the game situation at a given moment.
- **Action** is the move chosen by the agent.
- **Reward** tells the agent whether the move was good or bad.
- **Q-table** stores learned action values for states.

## Objective

To train a Snake-playing agent that learns good strategies over time using reinforcement learning.
