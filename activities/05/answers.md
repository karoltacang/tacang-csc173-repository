# Ask, Verify, Teach: Deep RL
Partner 1: Marcus Miguel L. Cuaton, 2023-1035 (ChatGPT) · Partner 2: Jann Kezia S. Alison, 2023-0040 (ChatGPT) · Partner 3: Karol Maeve L. Tacang, 2023-0107 (ChatGPT, Checker)



## Warm-up (each partner, before comparing)

**Partner 1:** W1. The agent receives rewards as feedback instead of being told which action is correct. W2. Approximately 0.84. W3. I would choose the longer middle route because a slip near the cliff can cause a large negative reward.

**Partner 2:** W1. A reinforcement learning agent gets rewards or penalties based on its actions instead of being directly given the correct answer. W2. γ ≈ 0.92, since the delayed reward becomes less valuable than the immediate +2. W3. I would take the longer path through the middle because the chance of slipping near a cliff could lead to a much bigger penalty.

**Partner 3:** W1. The environment gives reward feedback, not labeled correct answers. W2. About 0.84. W3. The middle route is preferable when the expected penalty from slipping near the cliff is greater than the cost of the detour.

## Station A (Partner 1)
Explore:
- A1. Slide 5, *Keep learning*, speed fast. First reached the trophy at episode 10. Reached the trophy in 10 of the last 10 after 23 episode. Final route takes 16 steps, which is the shortest path shown on the chart. Early episodes ended in the red traps (−10), then the steps per episode dropped.
- A2. Slide 6 trajectory: S₀ (level start), A₀ = Right, R₁ = 0, S₁ (enemy ahead), A₁ = Jump, R₂ = +1, S₂ (coin above), A₂ = Jump, R₃ = +5, S₃ (pipe ahead), A₃ = Right, R₄ = 0, S₄ (flag in sight), A₄ = Right, R₅ = +10, S₅ (episode ends). Total reward = 0 + 1 + 5 + 0 + 10 = 16.
- A3. Slide 8. The agent switches from *Feast later* to *Snack now* at γ ≈ 0.836, where 2 = 10·γ⁹. On the slider it still picks the feast at 0.84 (G = 2.08) and picks the snack at 0.83 (G = 1.87).
  - γ = 0.8 gives G(snack) = 2 × 0.8⁰ = 2.00 and G(feast) = 10 × 0.8⁹ = 10 × 0.134 = 1.34, so the snack wins.
  - γ = 0.9 gives G(snack) = 2.00 and G(feast) = 10 × 0.9⁹ = 10 × 0.387 = 3.87, so the feast wins.

Verify:

| # | AI answer checked | What the slides / calculator say | ChatGPT said | Mark and reason |
|---|---|---|---|---|
| 1 | Markov property examples | Slide 7 says the future depends only on the current state and action. Chess board is the slide's example where it holds. | A fully specified chess position (including turn and relevant rights) is Markov; a location-only state for a robot with hidden battery charge is not, because prior usage affects outcomes. | ✅ Consistent with slide 7: the state must contain the information needed to predict the next state. |
| 2 | γ analogy | Slides 7 and 8 say γ near 1 is far-sighted and γ near 0 is short-sighted. Below about 0.836 the snack wins. | Choosing a small snack immediately versus a larger meal later: low γ makes waiting less worthwhile; high γ preserves delayed rewards. | ✅ Slides 7–8: γ=0.8 gives feast 1.34, γ=0.9 gives feast 3.87; snack stays 2. |
| 3 | G₀ for rewards 0, +1, +5, 0, +10 with γ = 0.9 | G₀ = 0 + 0.9(1) + 0.81(5) + 0.729(0) + 0.6561(10) = 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511 | 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511. | ✅ Calculator and slide 7 indexing agree. |
| 4 | Own prompt. +10 three steps away, its index and value | Slide 28 says it is Rₜ₊₄, weighted by γ³, so 0.729 × 10 = 7.29. Slide 6 note says Rₜ₊₁ comes back together with the next state. | Under the deck’s delay convention, Rₜ₊₄ is weighted by γ³; 10 × 0.729 = 7.29. Rₜ₊₁ follows Aₜ. | ✅ Slides 6, 7 and 28 agree. |
| 5 | Trial and error vs the slide 5 robot | Robot falls into traps at first, then walks the 16-step route. This matches trial and error from slide 3. | An agent uses rewards from exploration to improve its choices; it is not given the correct action. | ✅ The supplied slide 5 demo reference supports this; personal run not recorded. |

Summary (3 bullets):
- An RL agent learns by acting in an environment and getting rewards. Nobody tells it the right move, so it learns by trial and error like the robot on slide 5.
- Each step goes state, action, then reward and next state. The reward for Aₜ is Rₜ₊₁ because it comes back together with the next state.
- The agent tries to maximize the return Gₜ, where a reward k steps away is multiplied by γᵏ. A high γ makes it far-sighted and a low γ makes it short-sighted, which is why the snack beats the feast below γ ≈ 0.836.

Quiz question for Partner 2 (answer at the bottom of this file): In the slide 6 loop, which reward does the agent get for action A₂, and what is its value?

## Station B (Partner 2)
Explore:
- B1. Slide 11. Deterministic, 100 samples gave Right 100, Up 0, Left 0, Down 0. Stochastic with π(Right∣s₅) = 0.7, first 100 gave Right 65, Up 35. After *Reset counts*, second 100 gave Right 71, Up 29. Neither run was exactly 70/30.
- B2. At π(Right∣s₅) = 0.5 the Right and Up arrows are the same thickness and both show 0.50. At 1.0 only the Right arrow is left (Up shows 0.00), so it looks the same as the deterministic policy. Moving the slider also resets the counts.
- B3. Slide 12 maze. The cell right next to the trophy is −1. The start cell is −7. A value of −8 means that cell is 8 steps from the trophy, since every step costs −1. It is the dead end at the bottom of the left branch.

Verify:

| # | AI answer checked | What the slides / calculator say | ChatGPT said | Mark and reason |
|---|---|---|---|---|
| 1 | Difference between Vπ(s) and Qπ(s, a) | Slide 12. V is the expected return from s following π. Q is the expected return from s after taking a first, then following π. | Vπ(s) averages returns under π from s; Qπ(s,a) fixes the first action. For example, with equal chances of Right and Up and Q values 8 and 4, V=6. | ✅ Slide 12 definitions agree; 0.5(8)+0.5(4)=6. |
| 2 | Why Q can pick actions without the transition probabilities | Slide 12 note says Q scores a state with a first action, which lets us pick actions without a model. With only V you need P(s′∣s, a) to know where each action leads (slide 13). | Q already scores each first action, so choose the largest Q to improve the policy. V alone needs transition and immediate reward information or experience estimating action values. | ✅ Slides 12–13 support the model-based lookahead distinction. |
| 3 | How many of 100 samples will be Right | About 70, not exactly. Expected value is 0.7 × 100 = 70, but each sample is random. The B1 runs give 65 and 71. Exact 70 is possible but not guaranteed; slide 11 illustrates sampling variation. | Expected Right count = 100 × 0.7 = 70; the realized count varies and can equal 70. | ✅ Calculator and slide 11 sampling principle agree; reference counts 65 and 71. |
| 4 | Own prompt. Is the slide 5 robot model-based or model-free | Model-free. Slide 5 note says it is tabular Q-learning. It only collects (s, a, r, s′) like slide 13 says. To be model-based it would need to know or learn P(s′∣s, a) and R(s, a). | Tabular Q-learning is model-free; for model-based planning the agent needs a transition model P(s′∣s,a) and reward model R(s,a). | ✅ Slides 5 and 13 agree. |

Summary (3 bullets):
- A policy maps states to actions. A deterministic policy always picks the same action, while a stochastic one samples from probabilities. That is why 100 samples at 0.7 give around 70 Right and rarely exactly 70.
- V(s) scores how good a state is and Q(s, a) scores a state together with a first action. Both are the expected return when the agent follows π.
- A model-based agent knows or learns P(s′∣s, a) and R(s, a) so it can plan ahead. A model-free agent like DQN or PPO only learns from (s, a, r, s′) experience.

Quiz question for Partner 1 (answer at the bottom of this file): On slide 12, what does a value of −8 mean, and why are all the values negative?

## Station C (Partner 1)
Explore:
- C1. Slide 16, agent on s₈, Right 100 times. 93 went as intended to s₉ and 7 slipped (5 to s₅, 2 to s₇), average reward 9.30. Agent on s₃, Right 100 times. 91 hit the wall and 9 slipped (3 to s₂, 6 to s₆), average reward −0.91. It is negative because Right from s₃ walks off the grid, so 90% of the time the agent gets −1 and stays. The expected value is 0.9 × (−1) + 0.05 × 0 + 0.05 × 0 = −0.90.
- C2. Slide 18 action values for s₈ (all V = 0). Right 9.00, Up 0.50, Left 0.50, Down −0.57 (−0.567 on slide 19).
- C3. Slide 19, *Run to convergence*, γ = 0.9, slip 10%. V(s₁) = 6.96, V(s₅) = 8.68, V(s₈) = 9.78. With s₆ as a cliff, V(s₃) = 4.67 and the arrow in s₃ points Left. Clicking s₃ shows Q(s₃, Down) = −8.370.

Q(s₈, a) by hand (all V = 0, γ = 0.9, s₉ terminal so its future value is 0):
- Right = 0.9 × (10 + 0.9 × 0) [s₉] + 0.05 × (0 + 0) [s₅] + 0.05 × (0 + 0) [s₇] = 9.0
- Up = 0.9 × 0 [s₅] + 0.05 × 0 [s₇] + 0.05 × 10 [s₉] = 0.5
- Left = 0.9 × 0 [s₇] + 0.05 × 0 [s₅] + 0.05 × 10 [s₉] = 0.5
- Down = 0.9 × (−1) [wall] + 0.0333 × 0 [s₅] + 0.0333 × 0 [s₇] + 0.0333 × 10 [s₉] = −0.9 + 0.333 = −0.567

Down has three other neighbours (s₅, s₇, s₉), so each slip gets 0.1 / 3. The other actions only have two other neighbours, so each slip gets 0.05.

Cliff check for s₃ (converged values with cliff, V(s₂) = 7.00). s₃ only has two neighbours, s₂ and s₆, so the whole 10% slip goes to whichever one is not the target.
- Down = 0.9 × (−10) [cliff] + 0.1 × (0 + 0.9 × 7.00) [s₂] = −9 + 0.63 = −8.37
- Left = 0.9 × (0 + 0.9 × 7.00) [s₂] + 0.1 × (−10) [cliff] = 5.67 − 1 = 4.67

Verify:

| # | AI answer checked | What the slides / calculator say | ChatGPT said | Mark and reason |
|---|---|---|---|---|
| 1 | Q(s₈, Right) | 9.0 (slides 18 and 19) | 0.9(10)+0.05(0)+0.05(0)=9.0. | ✅ Slide 18 first-sweep reference and calculation agree. |
| 2 | Q(s₈, Up) | 0.5 | 0.9(0)+0.05(0)+0.05(10)=0.5. | ✅ Slip to the goal accounts for 0.5. |
| 3 | Q(s₈, Left) | 0.5 | 0.9(0)+0.05(0)+0.05(10)=0.5. | ✅ Same first-sweep calculation. |
| 4 | Q(s₈, Down) | −0.567, slip split 3 ways because s₈ has three other neighbours | 0.9(−1)+(0.1/3)(0)+(0.1/3)(0)+(0.1/3)(10)=−0.566666… | ✅ Deck slip rule and slide 18 result agree; the wall is not a slip destination. |
| 5 | Why s₃ changes from Down to Left with the cliff | Down now steps into the −10 cliff 90% of the time. Left only risks the cliff on a 10% slip. Slide 19 shows the s₃ arrow Left and Q(s₃, Down) = −8.370. | Down reaches the cliff with probability 0.9; Left risks the cliff only with probability 0.1 and otherwise reaches s₂. | ✅ Slide 19 reference arrow is Left; Q(Down)=−8.370. |
| 6 | Own prompt. Q(s₃, Down) and Q(s₃, Left) with the cliff | −8.37 and 4.67. The slip from s₃ only has one other neighbour. | Q(Down)=−9+0.63=−8.37; Q(Left)=5.67−1=4.67. | ✅ Correct one-neighbour slip and terminal future value of zero. |

Summary (3 bullets):
- Moves in this Grid World are stochastic. 90% of the time the agent goes where it wants and the other 10% is split equally among the other neighbouring squares, so it has to plan for slips.
- The Bellman equation scores each action as a weighted average of the reward now plus γ times the value of the next square. Value iteration repeats this for every state until the values stop changing.
- An optimal policy π* selects a best action in each nonterminal state. When s₆ is a cliff, s₃ switches from Down to Left because choosing Down now risks the cliff with probability 0.9, whereas choosing Left risks it with probability 0.1.

Quiz question for Partner 2 (answer at the bottom of this file): On slide 16, if the agent is on s₃ and chooses Right, where can it end up and with what probabilities?

## Station D (Partner 2)
Explore:
- D1. Slide 22 greedy policy. s₁ → Left (0.5 > 0.2), s₂ → Right (0.8 > −0.1), s₃ → tie, either action (0.0 = 0.0), s₄ → Left (1.0 > −0.5). s₃ is the tie.
- D2. Slide 23. Grid side 100 gives 10,000 states × 4 actions = 40,000 Q-values (156.3 KiB as 32-bit floats). Screen 84 × 84 gives 256⁷⁰⁵⁶ ≈ 3.48 × 10^16,992 possible states (demo displays ≈ 10^16,992). The demo also says this is more than the ~10⁸⁰ atoms in the observable universe.
- D3. Slide 24. The value network (critic) outputs a single number, V(s) ≈ 7.3. The policy network (actor) outputs a probability for each action, Left 0.1, Right 0.7, Jump 0.2.
- D4. Slide 27, *Actor-Critic* highlights PPO, DDPG and SAC.

Power of 10 by hand. 84 × 84 = 7,056 pixels, each with 256 levels, so there are 256⁷⁰⁵⁶ images. log₁₀(256⁷⁰⁵⁶) = 7,056 × log₁₀ 256 = 7,056 × 2.40824 = 16,992.54. So the count is 10^16,992.54 ≈ 3.5 × 10^16,992. The demo prints ≈ 10^16,992. The slide 23 speaker note says about 10^16,991, inconsistent with the exact calculation and demo. The nearest integer exponent is 16,993, but the normalized scientific notation is 3.4769 × 10^16,992.

Verify:

| # | AI answer checked | What the slides / calculator say | ChatGPT said | Mark and reason |
|---|---|---|---|---|
| 1 | Why DQN is limited to discrete actions | Slide 26. Value-based learns Q and derives the policy with argmax Q, with one output per discrete action. Key disadvantage says restricted to discrete action spaces. | Standard DQN predicts one Q-value per discrete action and selects argmax. Continuous actions cannot be exhaustively enumerated this way. | ✅ Slide 26 gives the discrete-action limitation. |
| 2 | Experience replay and target networks | Slide 27 only says DQN introduced them to stabilize training. Any detail beyond that is not on the slides. | Replay samples stored transitions to reuse data and reduce correlation; a slowly updated target network stabilizes bootstrapped targets. | ✅ Slide 27 confirms stabilization; ❓ the detailed mechanisms are not explained there. |
| 3 | Why REINFORCE has high variance | Slide 27 says it updates on the full episodic return Gₜ. Slide 26 says very high variance in gradient estimates, leading to unstable training. | REINFORCE uses sampled full-episode returns; random trajectories can yield very different returns and noisy gradient estimates. | ✅ Slides 26–27 support the full-return/high-variance relationship. |
| 4 | Number of 84×84 images as a power of 10 | ≈ 3.5 × 10^16,992 (demo shows ≈ 10^16,992) | 256^7056 = 10^16992.541195… ≈ 3.4769 × 10^16992. | ✅ Calculator and demo’s exponent agree; speaker note is inconsistent. |
| 5 | Own prompt. Robot arm reaching a cup, and whether DQN works | Slide 27 Use Case lists DDPG for operating a robotic arm. SAC is also listed for continuous robotics. DQN does not fit because slide 26 says it is restricted to discrete actions. | DDPG directly supports continuous joint controls and is listed for robotic arms; SAC also fits. Standard DQN requires discrete actions unless the controls are discretized. | ✅ Slides 26–27 support the selection. |

Summary (3 bullets):
- A Q-table stores one value for every state-action pair. That works for a 3×3 grid, but an 84×84 grey screen has about 10^16,992 states, so a table cannot fit and exact state revisits may be very rare.
- Deep RL replaces the table with neural networks. In slide 24’s demo, the actor outputs action probabilities and the critic outputs one state-value estimate. In other designs the critic may estimate Q(s, a).
- Value-based methods like DQN work for discrete actions. Policy-based methods like REINFORCE learn π directly but have high variance. Actor-critic methods like PPO, DDPG and SAC combine both.

Quiz question for Partner 1 (answer at the bottom of this file): Which three algorithms on slide 27 are actor-critic?

## Teach-backs
| Station | Teacher | Listener | Claim the listener checked | Slide | ✅/❌ | Listener initials | Checker initials | Quiz answer given | Right? |
|---|---|---|---|---|---|---|---|---|---|
| A | Partner 1 | Partner 2 | The agent switches from Feast later to Snack now at γ ≈ 0.836 | 8 | ✅ Reference | JKSA (assigned) | KMLT (assigned) | R₃ = +5 (reference answer) | Correct reference; live response unrecorded |
| B | Partner 2 | Partner 1 | With π(Right∣s₅) = 0.7, 100 samples give about 70 Right but not exactly 70 | 11 | ✅ Reference | MMLC (assigned) | KMLT (assigned) | 8 steps at −1 per step (reference answer) | Correct reference; live response unrecorded |
| C | Partner 1 | Partner 2 | In the first sweep Q(s₈, Down) = −0.567 because 90% of the time it hits the wall | 18, 19 | ✅ Reference | JKSA (assigned) | KMLT (assigned) | 90% wall/stay (−1); 5% s₂ and 5% s₆ (0) (reference answer) | Correct reference; live response unrecorded |
| D | Partner 2 | Partner 1 | An 84×84 grey screen has about 10^16,992 possible states | 23 | ✅ Reference | MMLC (assigned) | KMLT (assigned) | PPO, DDPG, SAC (reference answer) | Correct reference; live response unrecorded |

Partner 3 (Checker): Karol Maeve L. Tacang (KMLT). Reference checks A-D agree with the supplied demo values and calculations, except for details marked ❓ and the overstatement corrected below. Assigned to ask quizzes and keep time. The reference initials above identify the assigned people rather than certify a completed check.

## Catch the AI

**Prompt:**

In the 3×3 Grid World, calculate Q(s₈, Down) using γ = 0.9 and initial V values of 0. The intended action happens with probability 0.9, while the remaining 0.1 is split equally between the two perpendicular directions. Moving outside the grid gives −1 and the agent stays in its current position. Entering s₉ gives +10 and ends the episode. Show the calculation.

**What the AI said:**

The AI calculated:

$$
Q(s_8,\text{Down}) =
0.9(-1)+0.05(0)+0.05(10)
$$

$$
Q(s_8,\text{Down})=-0.4
$$

It assumed that the 10% slip probability is divided between only the two perpendicular directions.

**Why it's wrong (slides 16 and 18):**

The lecture specifies that the 10% slip probability is shared equally among the other neighbouring squares, not just the two perpendicular directions. From s₈, the other neighbouring squares are s₅, s₇, and s₉. Therefore, each receives a probability of 0.1/3.

The correct calculation is:

$$
Q(s_8, Down) =
0.9(-1)+\frac{0.1}{3}(0)
+\frac{0.1}{3}(0)+\frac{0.1}{3}(10)
$$

$$
Q(s_8,\text{Down})=-0.9+0+0+0.3333
$$

$$
\boxed{Q(s_8,\text{Down})\approx -0.567}
$$

The AI's answer is incorrect because it divided the slip probability between only two squares instead of all three other neighbouring squares, as specified in the lecture.


## Exit ticket (each partner alone, no AI)
**Partner 1:** E1. State, action, reward and next state; the reward is the learning signal. E2. Less: 10 × 0.9³ = 7.29 < 8. E3. The agent avoids the cliff because a 10% slip may cause a −10 terminal penalty, reducing the expected return of the shorter route. E4. An 84×84 grayscale screen has 256⁷⁰⁵⁶ ≈ 3.48 × 10^16992 possible images, making a Q-table impractical; a neural Q-network approximates action values instead.

**Partner 2:** E1. Current state, action, reward and next state; reward supplies the learning feedback. E2. The delayed reward is worth less because 10 × 0.729 = 7.29, below 8. E3. The safer detour has a higher expected return because it reduces the probability of entering the −10 cliff. E4. The state space of pixel images is too large to enumerate; deep neural networks approximate the value or policy function.

**Partner 3:** E1. Sₜ, Aₜ, Rₜ₊₁ and Sₜ₊₁; the reward is the learning signal. E2. Less than +8: 0.9³ × 10 = 7.29. E3. Stochastic movement can lead to the cliff and end the episode with −10, making the longer route preferable in the demo. E4. There are 256^(84×84) possible grayscale observations, approximately 3.48 × 10^16992, so a neural function approximator replaces the tabular representation.

## Quiz answers
- Station A. R₃ = +5. The reward for A₂ (Jump at "coin above") comes back as R₃ together with S₃ (slide 6).
- Station B. −8 means the cell is 8 steps away from the trophy. Non-goal values are negative because every step costs −1 (slide 12).
- Station C. 90% it hits the wall, stays in s₃ and gets −1. 5% it slips to s₂ and 5% it slips to s₆, both with reward 0 (slide 16).
- Station D. PPO, DDPG and SAC (slide 27).
