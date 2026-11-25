Complete notes on paper for myself

# Notes on “Discovering cognitive strategies with tiny recurrent neural networks”

## Research question and motivation

- How do animals and humans learn from experience to make adaptive decisions?
- Bayesian inference and reinforcement learning (RL) give simple, extensible accounts of learning and choice. Their assumptions can also miss features of real behavior; repeatedly adding handcrafted rules risks researcher subjectivity.
- Neural networks make fewer structural assumptions and can predict behavior accurately, but large networks are hard to interpret.
- The paper’s proposal: fit **very small recurrent neural networks (RNNs)** to individual choices, then analyze their internal dynamics to discover interpretable cognitive strategies. The RNNs are fitted to observed behavior, rather than trained simply to maximize rewards in the task. The authors separately examine a task-optimized agent in Fig. 5.

## Tasks and data

- The paper covers **six reward-learning tasks across eight datasets**: three task types performed by animals (five datasets) and three performed by humans (three datasets).
- In the animal tasks, subjects initially choose between two actions, A₁ and A₂. A second-stage state, S₁ or S₂, has a reward probability. Subjects must learn which choices are more rewarding as the task changes.
  - **Reversal learning:** each action leads deterministically to one state; reward probabilities reverse unpredictably.
  - **Two-stage task:** action-to-state transitions are probabilistic, while state reward probabilities change.
  - **Transition-reversal two-stage task:** action-to-state transition probabilities can also reverse.
- The human tasks are **three-armed reversal learning** (three actions), **four-armed drifting bandit** (four actions and continuous rewards), and the **original two-stage task** (six actions across three choice states, including choices at the second stage). Participants completed about 150–200 trials each.
- The original human two-stage task has additional second-stage choices; it is not identical to the simpler animal two-stage task.

## The RNN architecture, in one line

**Input (last choice + resulting state + reward) → RNN (a GRU that updates its memory) → Output (probability of each choice on the next trial).**

For the two-choice animal tasks, the output is specifically **P(choose A₁)** and **P(choose A₂)**. The model predicts the subject’s *choice*, not whether the subject will get a reward. The human tasks use the same overall idea, adapted to their available choices and observations (Fig. 1a,b; Methods).

### What is a GRU, really?

A **GRU** (*gated recurrent unit*) is the part of this RNN that **keeps a small running memory and updates it after each trial**. Imagine keeping a few numbers that summarize what has happened so far. After a new choice and outcome, the GRU decides how much of those numbers to keep and how much to change. It then passes the updated numbers forward to help predict the next choice. The same GRU is reused on every trial; that repeated use of its own earlier memory is what makes the network **recurrent**.

For example, after a subject chooses A₁, reaches S₂, and receives no reward, the GRU uses that information to update its memory before predicting the next choice. *This illustrates how information moves through the model; it does not assume that every fitted GRU reacts to an omission in the same way.*

### What is *inside* the GRU?

At each trial, the GRU receives **two things**: the previous trial’s action, state, and reward (**input**) and its own memory from before that trial (**old hidden state**). It runs these through trainable weights and biases and computes the following parts (Methods, equation 1):

| Part | What it does in this model |
| --- | --- |
| **Learned weights and biases** | In a vanilla GRU, they combine the input with the old hidden state; in a switching GRU, the discrete input selects which recurrent weights and biases to use. Training adjusts these numbers rather than imposing a hand-designed RL update. |
| **Reset gate** | A sigmoid produces numbers between 0 and 1. They control how strongly the old hidden state contributes when constructing a possible new state. |
| **Update gate** | Another sigmoid produces numbers between 0 and 1. They control how much of the old hidden state is retained in the final new state. |
| **Candidate state** | A `tanh` transformation proposes a new hidden state using the input and the old state as filtered by the reset gate. |
| **State mixing** | The update gate mixes the candidate with the old hidden state to produce the hidden state for this trial. This state is carried to the next trial. |

The final mixing step is **new memory = (1 − update gate) × candidate + update gate × old memory**, applied separately to each GRU unit. Thus, an update-gate value near 1 keeps most of the old memory; a value near 0 uses mostly the candidate. The reset gate affects the *candidate calculation*, while the update gate affects the *final mix*. For a one-unit GRU these quantities are single numbers; for a *d*-unit GRU they are *d*-component vectors.

After the GRU, a **linear readout** computes one score for each action, and **softmax** converts those scores into choice probabilities. The GRU contains **reset and update gates, a candidate, and a recurrent hidden state**. The architecture described in the paper does **not** include a Transformer-style attention or layer-normalization component: its history is carried forward in its hidden state, rather than retrieved by attention over past trials.

### The paper’s precise version

- **Input on trial *t*:** previous action *a*ₜ₋₁, second-stage state *s*ₜ₋₁, and reward *r*ₜ₋₁. In reversal learning, the action determines the state.
- **One GRU layer:** combines that input with its memory from the preceding trial. Its *d* units produce a hidden state **h**ₜ containing *d* numbers; at the first trial **h**₁ = 0. A unit is one memory number, not a whole layer or a biological neuron.
- **Readout:** a linear layer turns **h**ₜ into one score per available action. **Softmax** turns those scores into choice probabilities that sum to 1.
- **Which GRU?** For the **one-unit animal models** reported in the main results, the paper uses a *switching GRU*: the discrete previous-trial input selects the recurrent weights and biases. There are four action–reward input combinations in animal reversal learning and eight action–state–reward combinations in the animal two-stage tasks. For **two or more units** in the animal results, the authors report ordinary (*vanilla*) GRUs. The distillation teacher additionally receives subject identity and has 20 recurrent units.

## Models and fitting

- The authors compare the RNNs with more than 30 classical cognitive models and variants, including model-free RL (with Q-learning variants), model-based RL, and Bayesian inference.
- Within a task, cognitive models and RNNs use the same observations to predict the next choice. For the animal tasks, these include the previous action, second-stage state, and reward. Previous observations update an internal state; the output is a policy giving the probability of each possible action.
- A **dynamical variable** is an internal quantity that changes from trial to trial, such as an action value, a belief, or one RNN unit’s activation. It differs from a **model parameter**, such as a fixed learning rate or network weight.
- The GRU hidden state fully specifies its internal state for predicting the next state. A vanilla GRU is a special case of the switching GRU with input-independent recurrent weights. On animal datasets, switching and vanilla GRUs performed similarly for *d* ≥ 2; switching GRUs performed better for *d* = 1.
- Models are fitted to predict choices by maximizing likelihood (equivalently, minimizing cross-entropy or negative log-likelihood). Animal model comparisons use **nested cross-validation** to select models and assess predictions on held-out data.
- RNNs have substantially more fitted parameters than classical models with the same number of dynamical variables. **Equal dimensionality is not equal parameter count**; the comparison asks what each model can represent with the same number of evolving state variables. Cross-validation helps assess whether greater flexibility improves predictions beyond the training data.
- With limited individual data, the authors use **knowledge distillation**: a larger teacher RNN learns from multiple subjects (with subject identity as an input), and a student RNN for one subject learns to match the teacher’s *choice probabilities*. The human analyses also use an interspersed split of trials for training, validation, and testing, rather than the animal nested-cross-validation protocol.

## Predictive results and dimensionality

- Across the animal datasets, RNNs predicted choices better than the tested classical models, including the ideal Bayesian observers. They also reproduced established choice measures such as behavior around reward reversals and stay probabilities after common and rare transitions (Fig. 1).
- At the group level, **two-unit RNNs** performed best in animal reversal learning and two-stage tasks, and a **four-unit RNN** performed best in the transition-reversal two-stage task; their performance was statistically equivalent to that of larger networks. The best number of units for an individual can differ.
- In the human tasks, **student RNNs with 5–20 units** gave the best fits. Even **2–4-unit RNNs** outperformed classical models of equal dimensionality (Fig. 2). Thus, the “one to four units” headline should not be taken to mean that one to four units were always optimal for humans.
- Tiny RNNs require more individual data than simpler cognitive models. In a representative mouse analysis, distillation let student RNNs outperform a comparison model with about **350 trials**, versus about **3,000 trials** for RNNs trained without distillation (Fig. 2b). This is an example, not a universal trial threshold.
- The number of units needed to optimize prediction gives an **estimate of behavioral dimensionality**: roughly, the smallest number of functions of the past needed to predict future choices. This is not a count of biological neurons. Limited data, slow hidden variables, and the network architecture can cause the estimate to be too low or too high.

## Interpreting the learned strategies

- The key method is to study fitted models as **discrete dynamical systems**: how does the internal state change after a particular action, state, and reward?
- For a one-dimensional, two-choice model, the **logit** is the log of the probability of choosing A₁ divided by the probability of choosing A₂. Plotting the change in logit against the current logit for each trial input gives a **phase portrait**. A fixed point is a preference that stays unchanged under repeated exposure to that input; its stability shows whether nearby preferences move toward it (Fig. 3).
- This allows direct comparison of model-free RL, Bayesian inference, and the fitted RNN. In a monkey example, unrewarded actions tended to move the RNN toward indifference, as in model-free RL; the Bayesian model instead treated an omission more like evidence in favor of the other action. The RNN also showed **state-dependent learning rates**, **state-dependent perseveration**, and a **reward-dependent choice bias** that the tested classical model variants missed.
- **Preference setpoints** summarize where repeated exposures to an input would drive preference. In animal two-stage tasks, the RNN sometimes showed **reward-induced indifference**: rewards following rare transitions drove preferences toward indifference rather than consistently favoring one action (Fig. 3).
- For models with more than one variable, the authors use **vector fields** and **dynamical regression** (Fig. 4). In a two-unit RNN fitted to a monkey, the value of an **unrewarded chosen action** drifted toward the *other action’s value*, rather than toward zero. Adding this “drift-to-the-other” rule to a classical model improved its fit. Analyses of the human tasks also revealed effects on chosen and unchosen actions absent from the classical models tested.
- The authors also analyze an RNN agent trained by **meta-RL to maximize rewards** (Fig. 5). Its dynamics after learning resembled a one-dimensional Bayesian strategy more than the model-based RL strategies they compared, but retained a distinct effect of input history. This result concerns the task-optimized artificial agent, not a fit to an animal’s choices.

## Takeaways and limits

- The main contribution combines better held-out choice prediction with a way to formulate and test specific hypotheses about learning and choice. The authors check several discovered effects with targeted tests and by adding RNN-inspired mechanisms to classical models.
- A small number of evolving state variables does **not** mean a model has few fitted parameters or that its units correspond directly to neurons.
- RNNs can need substantial data, and their interpretability and dimensionality estimates depend on model architecture and training. Predicting behavior and proposing a cognitive mechanism do not, by themselves, demonstrate its neural implementation.


More stuff misc:

Previous action, previous state, previous reward → GRU updates its hidden state → linear output → softmax → probabilities of the next actions.

At trial \(t\), the hidden state \(h_t\) summarizes the relevant past. Its size \(d\) is the number of RNN units. The model predicts the next choice from \(h_t\), then uses the observed action, state and reward to update its state for the following trial. It is trained to predict the subject’s choices, not to maximize rewards itself.

A GRU makes the update through three operations:
1. A reset gate controls how much of the old state enters a proposed new state.
2. A candidate state combines that selected history with the latest trial information.
3. An update gate blends the candidate with the old state: \(h_t=z_t h_{t-1}+(1-z_t)\tilde h_t\).

Six tasks in eight datasets
| Task | What changes, or what must be learned? |
|---|---|
| Two-action reversal learning | Which action is more likely to pay off switches unexpectedly. |
| Animal two-stage task | Actions usually, but not always, lead to particular states; the rewarding state changes. |
| Transition-reversal two-stage task | Both the rewarding state and the action-to-state mapping can switch. |
| Human three-armed reversal learning | Participants learn among three options as reward probabilities change. |
| Human four-armed drifting bandit | The rewards associated with four options drift over time. |
| Human original two-stage task | Participants choose at both stages while second-stage reward probabilities drift. |

Results/Figures:
Small RNNs outperform classical models in animal datasets, two unit network performs well in reversal and two stage task, four unit network performs best in transition reversal task.
Fitted networks reproduce familiar behavioral summaries

Flexible RNN needs considerable data → train larger teacher on many subjects
Knowledge distillation:
Subject identity: input → train small student to match teacher’s choice probabilities for one subject

One hidden variable and two choices → network state expressed as logit: Preference of A_1 over A_2 → phase portrait: plot current preference against change in preference

More units: single preference does not describe the whole state, plot two dimensional state update arrows and use dynamical regression to summarize updates.

Comparing with an AI agent: train larger RNN agent to earn rewards, learn dynamics resemble bayesian strategy more than model based RL

Behavioral dimensionality is the smallest number of changing variables a model needs to retain from the past to predict future choices well. Adding units stops improving → evidence that behavior is low dimensional


Beginning the project code:
I will start by focusing on Monkey reversal learning, can target: Fig. 1e–f (prediction and reversal behavior), Fig. 3b–c (interpretable dynamics)

| Task | Data |
|---|---|
| Reversal learning | 2 monkeys (Bartolo dataset) and 10 mice (Akam dataset) |
| Two-stage learning | 4 rats (Miller dataset) and 10 mice (Akam dataset) |
| Transition-reversal two-stage learning | 17 mice (Akam dataset) |
| Three-option reversal learning | 1,010 human participants (Suthaharan dataset) |
| Four-option drifting bandit | 975 human participants in the Bahrami dataset; 57 were excluded during preprocessing |
| Original two-stage task | 1,961 human participants (Gillan dataset) |

recap:
Fitted the tiny RNN to monkey reversal learning choices (bartolo, monkeys are V and W. The RNN learned to predict the recorded choices from earlier choices and rewards. Tested those predictions on held out blocks, then ran the fitted two unit RNN on a simulated reversal task. Feeding its own sampled choices and newly sampled rewards back into it. Did not model the data set's neural recordings
Comparison: GRUs versus one Q learning baseline
Eval: One train/test/val split per monkey
Reversal plot: SImulations based on 16 held out V and 14 W blocks
On my held out pslit, the 2 unit GRU had lower choice prediction error than Q learning for both monkies. This suports the results.