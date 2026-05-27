# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu

"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import util
from util import Stack
from util import Queue
from util import PriorityQueue

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]



def depthFirstSearch(problem: SearchProblem):
    """
    Search the deepest nodes in the search tree first.

    Your search algorithm needs to return a list of actions that reaches the
    goal. Make sure to implement a graph search algorithm.

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:
    
    print("Start:", problem.getStartState())
    print("Is the start a goal?", problem.isGoalState(problem.getStartState()))
    print("Start's successors:", problem.getSuccessors(problem.getStartState()))
    """
    "*** BEGIN YOUR CODE HERE ***"

    frontierNodes = Stack()
    startState = problem.getStartState()

    frontierNodes.push((startState, []))
    visitedPositions = set()

    while not frontierNodes.isEmpty():
        state, path = frontierNodes.pop()

        if state in visitedPositions:
            continue
        visitedPositions.add(state)

        if problem.isGoalState(state):
            return path

        for successor, action, step_cost in problem.getSuccessors(state):
            if successor not in visitedPositions:
                frontierNodes.push((successor, path + [action]))

    return []
    "*** END YOUR CODE HERE ***"

def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    "*** BEGIN YOUR CODE HERE ***"
    
    frontierNodes = Queue()
    startState = problem.getStartState()

    frontierNodes.push((startState, []))
    visitedPositions = set()

    while not frontierNodes.isEmpty():
        state, path = frontierNodes.pop()

        if state in visitedPositions:
            continue
        visitedPositions.add(state)

        if problem.isGoalState(state):
            return path
        
        for successor, action, step_cost in problem.getSuccessors(state):
            if successor not in visitedPositions:
                frontierNodes.push((successor, path + [action]))

    return []
    "*** END YOUR CODE HERE ***"

def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    "*** BEGIN YOUR CODE HERE ***"
    
    frontierNodes = PriorityQueue()
    startState = problem.getStartState()

    frontierNodes.push((startState, [], 0), 0)
    visitedPositions = {}

    while not frontierNodes.isEmpty():
        state, path, costSoFar = frontierNodes.pop()

        if state in visitedPositions and visitedPositions[state] <= costSoFar:
            continue
        visitedPositions[state] = costSoFar

        if problem.isGoalState(state):
            return path
        
        for successor, action, step_cost in problem.getSuccessors(state):
            newCost = costSoFar + step_cost
            if successor not in visitedPositions or newCost < visitedPositions[successor]:
                frontierNodes.push((successor, path + [action], newCost), newCost)

    return []

    "*** END YOUR CODE HERE ***"

def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    "*** BEGIN YOUR CODE HERE ***"

    frontierNodes = PriorityQueue()
    startState = problem.getStartState()

    """
    Set initial path cost g(start) = 0
    Compute f(start) = g(start) + h(start)
    push the start node into the fringe with its f-value
    """
    startCost = 0
    startPriority = startCost + heuristic(startState, problem)
    frontierNodes.push((startState, [], startCost), startPriority)

    """
    Initialize closed/best-cost table: maps
    state -> best g(state) found so far
    """
    visitedPositions = {}

    """Main graph-search loop: continue until fringe 
    is emptyMain graph-search loop: continue until 
    fringe is empty 
    """
    while not frontierNodes.isEmpty():
        state, path, costSoFar = frontierNodes.pop()

        """
        If state is already in closed table and 
        has a lower cost, skip it
        """
        if state in visitedPositions and visitedPositions[state] <= costSoFar:
            continue
        
        """
        Record the best g(state) seen so far 
        """
        visitedPositions[state] = costSoFar

        if problem.isGoalState(state):
            return path

        for successor, action, stepCost in problem.getSuccessors(state):
            """
            Compute g(successor) = g(state) + cost(state, action, successor)
            Compute f(successor) = g(successor) + h(successor)
            push the successor into the fringe with its f-value
            """
            newCost = costSoFar + stepCost             
            priority = newCost + heuristic(successor, problem)  

            """
            If this path improves the best known g for 
            successor, enqueue it
            """
            if successor not in visitedPositions or newCost < visitedPositions[successor]:
                frontierNodes.push((successor, path + [action], newCost), priority)

    """
    fringe/frontierNodes empty. 
    Return the path to the goal
    if fringe were empty automatically returns failure
    """
    return []
    "*** END YOUR CODE HERE ***"

# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
