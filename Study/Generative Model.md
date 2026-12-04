
>[!idea] 
>We identify the objects being generated as vector $z \in R^d$  

The task of generating objects that are represented as vectors $z \in R^d$ as images, videos, and molecular structures.

>[!idea]
>Generating an object z is modeled as sampling from the data distribution $z ~ p_{data}$

There are different photos to represent a dog, the probability distribution to generate a dog is $p_{data}$.

Also can understand as a PDF (probability density function) it gives any object (vector z represent a photo) a likelihood greater than 0, $p(z) \ge 0$ 

Generation is the task of generating samples from a probability distribution $p_{data}$ having access to a dataset of samples $z_1, . . . , z_N ∼ p_{data}$ during training. (~ means sample)

>[!idea]
>A dataset consists of a finite number of samples $z_1, . . . , z_N ∼ p_{data}$

>[!idea]
>Guided generation involves sampling from $z ∼ p_{data}(·|y)$, where y is a conditioning variable.

Guided generation assumes that we condition the distribution on a label y and we want to sample from $p_{data}(·|y)$ having access to data set of pairs $(z_1, y) . . . , (z_N , y)$ during training.

# Flow Model


A solution to an ODE is defined by a trajectory (function)  $X : [0,1] \mapsto \mathbb{R}^d$
that map time t to some location in space $\mathbb{R}^d$

A vector field $u: \mathbb{R}^d \times [0, 1] \mapsto \mathbb{R}^d$
for every time t and location x we get a vector $u_t(x) \in R^d$ specifying a velocity in space

For an initial condition $X_0=x_0$, a trajectory of the ODE is recovered via $X_t = \psi_t(X_0)$

**flows exist and are unique solutions to ODEs**

Use **Euler method** to update $X_{t+h}=X_{t}+hu_t(X_t)$

We can construct a **neural network vector field** $u^{\theta}_t$ 

A flow model is:
$$
\begin{align}
X_0 &\sim p_{\text{init}} \\
\frac{\mathrm{d}}{\mathrm{d}t} X_t &= u_t^{\theta}(X_t)
\end{align}
$$

Our goal is to make endpoint $X_1 \sim p_{\text{data}} \quad \Leftrightarrow \quad \psi_1^{\theta}(X_0) \sim p_{\text{data}}$

Now amend the last equation to make it stochastic:
$$
X_{t+h} = X_t + \underbrace{h\,u_t(X_t)}_{\text{deterministic}} + \sigma_t \underbrace{\left(W_{t+h} - W_t\right)}_{\text{stochastic}} + \underbrace{h\,R_t(h)}_{\text{error term}}
$$
