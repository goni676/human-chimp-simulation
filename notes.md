GEVA MODEL

Consider:
r = recombination rate per base per generation
T = TMRCA (in generations)
d = distance from the focal site to the first recombination event in one direction (in base pairs) 
N(d) = number of recombination events along d bases

Assume T is given. Each pair has two lineages, extending from the present to the MRCA, each of length T. Thus, there are 2T generations in total during which recombination events can occur. 

In the naive model, N(d) is Poisson-distributed with mean 2rTd. The probability of no recombination event within d bases is equal to the probability that D > d. Thus:
P(D>d|T)=P(N(d)=0|T)=e^(-2rTd)→
P(D≤d)=1-e^(-2rTd)→f_D (d│T)=2rTe^(-2rTd)

We want to use d from both sides (h = d_r+d_l), so:

p(d_l,d_r|T)=(2rT)^2 e^(-2rT(d_l+d_r))

Prior Distribution of Coalescence Time 
The waiting time until the first coalescent event for two randomly sampled lineages is exponentially distributed with rate 1/2Ne, with probability density:
p(T) = (1/2Ne)  e^((-T/2Ne) ),for T ≥ 0

Posterior Distribution
According to Base theorem:
p(T│d_l,d_r )=p(d_l,d_r│T)p(T)=(2rT)^2 e^(-2rT(d_l+d_r))∙(1/2Ne)  e^((-T/2Ne) )


ideas:
- class of mutations which, on one hand, is not fixed in humans, so it appears recent, but actually it's very old. It's so old that there was time for the mutation to flip back again and expand sufficiently in modern-day humans. 