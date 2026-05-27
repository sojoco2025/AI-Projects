# valueIterationAgents.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# valueIterationAgents.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


import mdp, util

from learningAgents import ValueEstimationAgent
import collections

class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        # Write value iteration code here
        "*** BEGIN YOUR CODE HERE ***"
        
        for _ in range(self.iterations):
            # Use a fresh counter to store V_{k+1}
            newValues = util.Counter()
 
            # Loop over all states
            for state in self.mdp.getStates():
                # Terminal states have value 0, and no actions
                if self.mdp.isTerminal(state):
                    newValues[state] = 0.0
                    continue
    
                actions = self.mdp.getPossibleActions(state)
                if not actions:
                    # No available actions => value 0
                    newValues[state] = 0.0
                    continue
    
                # Compute max_a Q_k(s, a) using current self.values
                qValues = [
                    self.computeQValueFromValues(state, action)
                    for action in actions
                ]
                newValues[state] = max(qValues)
 
            # Replace old values with the batch-updated ones
            self.values = newValues
        "*** END YOUR CODE HERE ***"

    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]


    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        "*** BEGIN YOUR CODE HERE ***"
        qValue = 0.0
        # Sum_{s'} T(s,a,s') [ R(s,a,s') + gamma * V(s') ]
        for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action):
            reward = self.mdp.getReward(state, action, nextState)
            qValue += prob * (reward + self.discount * self.values[nextState])
        return qValue
        "*** END YOUR CODE HERE ***"
        

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        "*** BEGIN YOUR CODE HERE ***"
        # If terminal or no actions, no policy
        if self.mdp.isTerminal(state):
            return None
 
        actions = self.mdp.getPossibleActions(state)
        if not actions:
            return None
 
        # Pick argmax_a Q(s,a)
        bestAction = None
        bestValue = float('-inf')
        for action in actions:
            qValue = self.computeQValueFromValues(state, action)
            if qValue > bestValue:
                bestValue = qValue
                bestAction = action
        return bestAction
        
        "*** END YOUR CODE HERE ***"

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)

class AsynchronousValueIterationAgent(ValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        An AsynchronousValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs cyclic value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 1000):
        """
          Your cyclic value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy. Each iteration
          updates the value of only one state, which cycles through
          the states list. If the chosen state is terminal, nothing
          happens in that iteration.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state)
              mdp.isTerminal(state)
        """
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        # Write value iteration code here
        "*** BEGIN YOUR CODE HERE ***"
        
        states = self.mdp.getStates()
        if not states:
            return
 
        numStates = len(states)
 
        for i in range(self.iterations):
            state = states[i % numStates]
 
            # If terminal, do nothing this iteration
            if self.mdp.isTerminal(state):
                continue
 
            actions = self.mdp.getPossibleActions(state)
            if not actions:
                # No actions => no future rewards; leave value as is (or 0)
                continue
 
            # In-place update: use current self.values for Q-computation
            bestQ = float('-inf')
            for action in actions:
                qValue = self.computeQValueFromValues(state, action)
                if qValue > bestQ:
                    bestQ = qValue
 
            self.values[state] = bestQ
        
        "*** END YOUR CODE HERE ***"

class PrioritizedSweepingValueIterationAgent(AsynchronousValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A PrioritizedSweepingValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs prioritized sweeping value iteration
        for a given number of iterations using the supplied parameters.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100, theta = 1e-5):
        """
          Your prioritized sweeping value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy.
        """
        self.theta = theta
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        "*** BEGIN YOUR CODE HERE ***"
        # 1. Compute predecessors of all states
        states = self.mdp.getStates()
        predecessors = {s: set() for s in states}
 
        for p in states:
            actions = self.mdp.getPossibleActions(p)
            for action in actions:
                for nextState, prob in self.mdp.getTransitionStatesAndProbs(p, action):
                    if prob > 0:
                        predecessors[nextState].add(p)
 
        # 2. Initialize an empty priority queue
        pq = util.PriorityQueue()
 
        # For each non-terminal state, compute initial diff and push into pq
        for s in states:
            if self.mdp.isTerminal(s):
                continue
 
            actions = self.mdp.getPossibleActions(s)
            if not actions:
                continue
 
            # Best Q-value from s under current values
            qValues = [self.computeQValueFromValues(s, a) for a in actions]
            maxQ = max(qValues)
            diff = abs(self.values[s] - maxQ)
 
            # Use negative priority because PriorityQueue is a min-heap
            pq.update(s, -diff)
 
        # 3. Perform prioritized sweeping updates
        for _ in range(self.iterations):
            if pq.isEmpty():
                break
 
            s = pq.pop()
 
            # Update s's value if it is not terminal
            if not self.mdp.isTerminal(s):
                actions = self.mdp.getPossibleActions(s)
                if actions:
                    qValues = [self.computeQValueFromValues(s, a) for a in actions]
                    self.values[s] = max(qValues)
 
            # For each predecessor p of s, possibly push/update it in the queue
            for p in predecessors[s]:
                if self.mdp.isTerminal(p):
                    continue
 
                actionsP = self.mdp.getPossibleActions(p)
                if not actionsP:
                    continue
 
                qValuesP = [self.computeQValueFromValues(p, a) for a in actionsP]
                maxQ_p = max(qValuesP)
                diff = abs(self.values[p] - maxQ_p)
 
                if diff > self.theta:
                    pq.update(p, -diff)
       
        "*** END YOUR CODE HERE ***"
        

