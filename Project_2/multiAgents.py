# multiAgents.py
# --------------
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


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** BEGIN YOUR CODE HERE ***"
        # ----------------------------------------------------------------------
        # Base score starts from the successor state's game score
        # (this already includes things like food eaten and time penalties)
        # ----------------------------------------------------------------------
        score = successorGameState.getScore()
 
        # ----------------------------------------------------------------------
        # Penalize stopping to encourage movement
        # ----------------------------------------------------------------------
        if action == Directions.STOP:
            score -= 5.0
 
        # ----------------------------------------------------------------------
        # Encourage Pacman to move toward the nearest food
        # ----------------------------------------------------------------------
        foodPositions = newFood.asList()
        if foodPositions:
            # Compute Manhattan distance to each remaining food pellet
            distancesToFood = [manhattanDistance(newPos, foodPos) for foodPos in foodPositions]
            # Identify the closest food pellet distance
            closestFoodDistance = min(distancesToFood)
            # Use reciprocal of distance so nearer food increases score more,
            # consistent with the “reciprocal of important values” hint
            score += 1.0 / (1.0 + closestFoodDistance)
 
        # ----------------------------------------------------------------------
        # Incorporate ghost distances and scared timers
        # ----------------------------------------------------------------------
        for ghostState, scaredTime in zip(newGhostStates, newScaredTimes):
            # Extract this ghost's position
            ghostPos = ghostState.getPosition()
            # Compute Manhattan distance from Pacman to this ghost
            distanceToGhost = manhattanDistance(newPos, ghostPos)
 
        if scaredTime > 0:
            # When ghosts are scared, it is good to move closer and try to eat them
            # Use reciprocal of distance to reward getting close
            score += 2.0 / (1.0 + distanceToGhost)
        else:
            # When ghosts are not scared, strongly penalize being very close
            if distanceToGhost <= 1:
                # Large negative penalty for being adjacent to an active ghost
                score -= 10.0
            # Mild penalty that decreases with distance to encourage keeping some space
            score -= 0.5 / (1.0 + distanceToGhost)
 
        # Return the final combined heuristic score
        return score
        
        "*** END YOUR CODE HERE ***"
        # ^^^ you should return something in the above block
        # but by default, this is the evaluation function before you put your code in
        #return successorGameState.getScore()

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** BEGIN YOUR CODE HERE ***"
        
        # ------------------------------------------------------------------
        # Helper function that returns the minimax value of a state.
        # Arguments:
        #   state: current GameState being evaluated
        #   depth: current depth measured in Pacman moves (plies)
        #   agentIndex: index of the agent whose turn it is (0 = Pacman,
        #               1..N-1 = ghosts)
        # ------------------------------------------------------------------
        def minimaxValue(state, depth, agentIndex):
            # If the state is terminal (win or lose) or the maximum depth is
            # reached (measured in Pacman moves), evaluate the state.
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
 
            # Total number of agents (1 Pacman + some ghosts)
            numAgents = state.getNumAgents()
 
            # When agentIndex is 0, it is Pacman's (maximizer's) turn
            if agentIndex == 0:
                return maxValue(state, depth, agentIndex)
            # Otherwise, it is a ghost's (minimizer's) turn
            else:
                return minValue(state, depth, agentIndex)
 
        # ------------------------------------------------------------------
        # Compute the maximizer's (Pacman's) value at a state.
        # This function assumes agentIndex == 0.
        # ------------------------------------------------------------------
        def maxValue(state, depth, agentIndex):
            # Initialize best value to negative infinity for maximization
            bestValue = float("-inf")
 
            # Retrieve all legal actions available to Pacman in this state
            legalActions = state.getLegalActions(agentIndex)
 
            # If there are no legal actions, evaluate the state directly
            if not legalActions:
                return self.evaluationFunction(state)
 
            # For each legal action, compute the minimax value of the successor
            for action in legalActions:
                # Generate successor after Pacman takes this action
                successorState = state.generateSuccessor(agentIndex, action)
                # Next agent is the first ghost (index 1), depth does not
                # increase until all ghosts have moved
                successorValue = minimaxValue(successorState, depth, 1)
                # Update best value with the maximum over successors
                bestValue = max(bestValue, successorValue)
 
            # Return the best achievable value for Pacman
            return bestValue
 
        # ------------------------------------------------------------------
        # Compute a minimizer (ghost) node's value at a state.
        # This function assumes agentIndex > 0.
        # ------------------------------------------------------------------
        def minValue(state, depth, agentIndex):
            # Initialize best value to positive infinity for minimization
            bestValue = float("inf")
 
            # Retrieve all legal actions available to this ghost
            legalActions = state.getLegalActions(agentIndex)
 
            # If the ghost has no legal actions, evaluate the state directly
            if not legalActions:
                return self.evaluationFunction(state)
 
            # Determine index of next agent
            numAgents = state.getNumAgents()
            nextAgentIndex = (agentIndex + 1) % numAgents
 
            # Determine whether we advance the depth after this agent
            # Depth increases when we cycle back to Pacman (agent 0)
            nextDepth = depth
            if nextAgentIndex == 0:
                nextDepth = depth + 1
 
            # For each legal ghost action, compute minimax value of successor
            for action in legalActions:
                successorState = state.generateSuccessor(agentIndex, action)
                successorValue = minimaxValue(successorState, nextDepth, nextAgentIndex)
                bestValue = min(bestValue, successorValue)
 
            # Return the worst (minimum) value from Pacman's perspective
            return bestValue
 
        # ------------------------------------------------------------------
        # At the root, choose the action with the highest minimax value.
        # ------------------------------------------------------------------
        bestAction = None
        bestValue = float("-inf")
 
        # Pacman is always agent index 0 at the root
        legalActions = gameState.getLegalActions(0)
 
        # If no legal actions, simply return STOP
        if not legalActions:
            return Directions.STOP
 
        for action in legalActions:
            # Generate successor after Pacman takes this root action
            successorState = gameState.generateSuccessor(0, action)
            # Evaluate successor by starting minimax from the first ghost
            value = minimaxValue(successorState, 0, 1)
            # Keep track of the best value and corresponding action
            if value > bestValue:
                bestValue = value
                bestAction = action
 
        # Return the action that maximizes the minimax value
        return bestAction
        "*** END YOUR CODE HERE ***"

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** BEGIN YOUR CODE HERE ***"
        # ------------------------------------------------------------------
        # Helper function that returns the minimax value of a state using
        # alpha-beta pruning.
        # Arguments:
        #   state: current GameState being evaluated
        #   depth: current depth measured in Pacman moves (plies)
        #   agentIndex: index of the agent whose turn it is
        #   alpha: best value found so far along the path for any MAX node
        #   beta: best value found so far along the path for any MIN node
        # ------------------------------------------------------------------
        def alphabetaValue(state, depth, agentIndex, alpha, beta):
            # Terminal state or depth limit: evaluate using the evaluation function
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
 
            # Decide whether this node is a maximizer (Pacman) or minimizer (ghost)
            if agentIndex == 0:
                return maxValue(state, depth, agentIndex, alpha, beta)
            else:
                return minValue(state, depth, agentIndex, alpha, beta)
 
        # ------------------------------------------------------------------
        # Pacman (maximizing) node with alpha-beta pruning.
        # ------------------------------------------------------------------
        def maxValue(state, depth, agentIndex, alpha, beta):
            # Initialize best value to negative infinity
            bestValue = float("-inf")
 
            # Retrieve legal actions for Pacman
            legalActions = state.getLegalActions(agentIndex)
 
            # If Pacman has no legal actions, evaluate the state directly
            if not legalActions:
                return self.evaluationFunction(state)
 
            # Process children in the order returned by getLegalActions
            for action in legalActions:
                successorState = state.generateSuccessor(agentIndex, action)
                # Next agent is the first ghost (index 1)
                value = alphabetaValue(successorState, depth, 1, alpha, beta)
                # Update best value for this MAX node
                bestValue = max(bestValue, value)
                # Update alpha with the best value seen on a MAX path
                alpha = max(alpha, bestValue)
                # If bestValue is strictly greater than beta, prune remaining children
                if bestValue > beta:
                    break
 
            # Return best value achievable for Pacman
            return bestValue
 
        # ------------------------------------------------------------------
        # Ghost (minimizing) node with alpha-beta pruning.
        # ------------------------------------------------------------------
        def minValue(state, depth, agentIndex, alpha, beta):
            # Initialize best value to positive infinity
            bestValue = float("inf")
 
            # Retrieve legal actions for this ghost
            legalActions = state.getLegalActions(agentIndex)
 
            # If the ghost has no legal actions, evaluate the state directly
            if not legalActions:
                return self.evaluationFunction(state)
 
            # Compute indices for the next agent and depth
            numAgents = state.getNumAgents()
            nextAgentIndex = (agentIndex + 1) % numAgents
            nextDepth = depth
            if nextAgentIndex == 0:
                # When we cycle back to Pacman, we have completed one ply
                nextDepth = depth + 1
 
            # Process successors in the given order to match the autograder
            for action in legalActions:
                successorState = state.generateSuccessor(agentIndex, action)
                value = alphabetaValue(successorState, nextDepth, nextAgentIndex, alpha, beta)
                # Update best value for this MIN node
                bestValue = min(bestValue, value)
                # Update beta with the best value seen on a MIN path
                beta = min(beta, bestValue)
                # If bestValue is strictly less than alpha, prune remaining children
                if bestValue < alpha:
                    break
 
            # Return worst value from Pacman's point of view
            return bestValue
 
        # ------------------------------------------------------------------
        # Root call: iterate over Pacman's actions and choose the one with
        # the highest alpha-beta value.
        # ------------------------------------------------------------------
        bestAction = None
        bestValue = float("-inf")
        alpha = float("-inf")
        beta = float("inf")
 
        # Pacman (agent 0) legal actions at root
        legalActions = gameState.getLegalActions(0)
        if not legalActions:
            return Directions.STOP
 
        for action in legalActions:
            successorState = gameState.generateSuccessor(0, action)
            # Evaluate successor starting from first ghost (agent 1)
            value = alphabetaValue(successorState, 0, 1, alpha, beta)
            # Update best action if this value is better
            if value > bestValue:
                bestValue = value
                bestAction = action
            # Update alpha after considering this child
            alpha = max(alpha, bestValue)
 
        # Return action with highest minimax value under alpha-beta pruning
        return bestAction
        
        "*** END YOUR CODE HERE ***"

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** BEGIN YOUR CODE HERE ***"
        # ------------------------------------------------------------------
        # Helper that returns the expectimax value of a state.
        # Arguments:
        #   state: current GameState
        #   depth: current depth in Pacman moves
        #   agentIndex: index of current agent
        # ------------------------------------------------------------------
        def expectimaxValue(state, depth, agentIndex):
            # Terminal or maximum depth: evaluate the state
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
 
            # Pacman is modeled as a max agent
            if agentIndex == 0:
                return maxValue(state, depth, agentIndex)
            # Ghosts are modeled as chance nodes with uniform distributions
            else:
                return expectedValue(state, depth, agentIndex)
 
        # ------------------------------------------------------------------
        # Pacman (maximizer) node for expectimax.
        # ------------------------------------------------------------------
        def maxValue(state, depth, agentIndex):
            # Start with negative infinity for maximization
            bestValue = float("-inf")
 
            # Retrieve legal actions for Pacman
            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state)
 
            # For each action, compute expected value of successor
            for action in legalActions:
                successorState = state.generateSuccessor(agentIndex, action)
                value = expectimaxValue(successorState, depth, 1)
                bestValue = max(bestValue, value)
 
            # Return best expected outcome for Pacman
            return bestValue
 
        # ------------------------------------------------------------------
        # Ghost (chance) node for expectimax.
        # ------------------------------------------------------------------
        def expectedValue(state, depth, agentIndex):
            # Retrieve all legal actions for this ghost
            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state)
 
            # Compute probability of each action under a uniform policy
            numActions = len(legalActions)
            probability = 1.0 / float(numActions)
 
            numAgents = state.getNumAgents()
            nextAgentIndex = (agentIndex + 1) % numAgents
            nextDepth = depth
            if nextAgentIndex == 0:
                # After final ghost, increment depth when returning to Pacman
                nextDepth = depth + 1
 
            # Compute expectation by averaging successor values
            expectedTotal = 0.0
            for action in legalActions:
                successorState = state.generateSuccessor(agentIndex, action)
                value = expectimaxValue(successorState, nextDepth, nextAgentIndex)
                expectedTotal += probability * value
 
            # Return expected value from Pacman's point of view
            return expectedTotal
 
        # ------------------------------------------------------------------
        # At the root, choose the action with the highest expected value.
        # ------------------------------------------------------------------
        bestAction = None
        bestValue = float("-inf")
 
        legalActions = gameState.getLegalActions(0)
        if not legalActions:
            return Directions.STOP
 
        for action in legalActions:
            successorState = gameState.generateSuccessor(0, action)
            value = expectimaxValue(successorState, 0, 1)
            if value > bestValue:
                bestValue = value
                bestAction = action
 
        # Return the action with the highest expected utility
        return bestAction
        
        "*** END YOUR CODE HERE ***"

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: 
    This evaluation function considers several key factors to assess the quality of a game state:
    
    1. Current Score: primary factor is the current score, 
       which reflects progress in the game.
    2. Food Proximity: function calculates the distance 
       to the nearest food pellet. 
       A shorter distance is better, so the inverse of this distance is 
       added to the score.
    3. Ghost Proximity: function also considers the distance to the 
       nearest ghost. If a ghost is too close (within a certain threshold), 
       the function returns a very low score to avoid danger.
    4. Capsule Proximity: function considers the distance to the 
       nearest power pellet (capsule). Getting a power pellet can 
       temporarily turn the tables on ghosts, so this is a positive factor.
    5. Number of Remaining Food Pellets: 
       Fewer food pellets remaining means the game is progressing, 
       so this is a positive factor.
    6. Number of Remaining Ghosts: 
       Fewer ghosts remaining means the game is progressing, so this is 
       a positive factor.
    """
    "*** BEGIN YOUR CODE HERE ***"
    # ----------------------------------------------------------------------
    # Extract basic information from the current GameState
    # ----------------------------------------------------------------------
    # Pacman's current position
    pacmanPos = currentGameState.getPacmanPosition()
    # Grid of remaining food pellets
    foodGrid = currentGameState.getFood()
    # List of positions of remaining food pellets
    foodPositions = foodGrid.asList()
    # List of capsules still on the board
    capsulePositions = currentGameState.getCapsules()
    # Ghost state objects, including positions and scared timers
    ghostStates = currentGameState.getGhostStates()
    # Extract scared timers for each ghost
    scaredTimes = [ghostState.scaredTimer for ghostState in ghostStates]
 
    # ----------------------------------------------------------------------
    # Start from the current game score as a baseline
    # ----------------------------------------------------------------------
    score = currentGameState.getScore()
 
    # ----------------------------------------------------------------------
    # Feature 1: Encourage fewer remaining food pellets
    # ----------------------------------------------------------------------
    numFoodLeft = len(foodPositions)
    # Subtract a small amount per remaining food pellet so states with less
    # uneaten food are preferred
    score -= 2.0 * numFoodLeft
 
    # ----------------------------------------------------------------------
    # Feature 2: Distance to the nearest food pellet
    # ----------------------------------------------------------------------
    if foodPositions:
        # Compute Manhattan distances to each remaining food pellet
        distancesToFood = [manhattanDistance(pacmanPos, foodPos) for foodPos in foodPositions]
        closestFoodDistance = min(distancesToFood)
        # Use reciprocal so closer food gives a larger positive contribution
        score += 5.0 / (1.0 + closestFoodDistance)
 
    # ----------------------------------------------------------------------
    # Feature 3: Distance to the closest capsule
    # ----------------------------------------------------------------------
    if capsulePositions:
        distancesToCapsules = [manhattanDistance(pacmanPos, capPos) for capPos in capsulePositions]
        closestCapsuleDistance = min(distancesToCapsules)
        # Slight reward for being close to a capsule, which can be strategically useful
        score += 3.0 / (1.0 + closestCapsuleDistance)
 
    # ----------------------------------------------------------------------
    # Feature 4: Ghost distances and scared timers
    # ----------------------------------------------------------------------
    for ghostState, scaredTime in zip(ghostStates, scaredTimes):
        ghostPos = ghostState.getPosition()
        distanceToGhost = manhattanDistance(pacmanPos, ghostPos)
 
        if scaredTime > 0:
            # When ghosts are scared, we want to get closer and try to eat them.
            # Reward proximity to scared ghosts using a reciprocal distance.
            score += 8.0 / (1.0 + distanceToGhost)
        else:
            # For active ghosts, heavily penalize being very close
            if distanceToGhost <= 1:
                # Very large penalty for being adjacent to a dangerous ghost
                score -= 200.0
            # Mild penalty that decreases with distance, encouraging safe spacing
            score -= 4.0 / (1.0 + distanceToGhost)
 
    # ----------------------------------------------------------------------
    # Return the combined weighted feature score
    # ----------------------------------------------------------------------
    return score
    
    "*** END YOUR CODE HERE ***"

# Abbreviation
better = betterEvaluationFunction
