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
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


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

    # Frontier nodes is a "to‑do" pile
    # always pick up the most recently added job first, 
    # which drives the search deep.
    frontierNodes = Stack()
    start_state = problem.getStartState()

    # Each item on the stack: (state, path_to_state)
    frontierNodes.push((start_state, []))
    visited = set()

    while not frontierNodes.isEmpty():
        state, path = frontierNodes.pop()

        # If already expanded this state, skip it
        if state in visited:
            continue
        visited.add(state)

        # check Goal state: if reached a goal state, 
        # the path built is a complete solution, 
        # so return it. 
        if problem.isGoalState(state):
            return path

        # Expand successors
        for successor, action, step_cost in problem.getSuccessors(state):
            if successor not in visited:
                frontierNodes.push((successor, path + [action]))

    # If no solution found (shouldn't happen for these problems)
    return []
    "*** END YOUR CODE HERE ***"

def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    "*** BEGIN YOUR CODE HERE ***"

    # Here frontierNodes structure behaves like a checkout line: 
    # first in, first out. That guarantees expand shallower 
    # states before deeper ones.
    frontierNodes = Queue()
    start_state = problem.getStartState()

    # Each item in the queue: (state, path_to_state)
    frontierNodes.push((start_state, []))
    visited = set()

    while not frontierNodes.isEmpty():
        state, path = frontierNodes.pop()

        # If already expanded this state, skip it
        if state in visited:
            continue
        visited.add(state)

        # check Goal state: if reached a goal state, 
        # the path built is a complete solution, 
        # so return it. 
        if problem.isGoalState(state):
            return path

        # Expand successors
        for successor, action, step_cost in problem.getSuccessors(state):
            if successor not in visited:
                frontierNodes.push((successor, path + [action]))

    # If no solution found
    return []
    "*** END YOUR CODE HERE ***"

def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    "*** BEGIN YOUR CODE HERE ***"
    
    # frontierNodes is a priority queue: always chase 
    # the currently cheapest path found so far, 
    # regardless of depth, like Dijkstra’s algorithm.
    frontierNodes = PriorityQueue()
    start_state = problem.getStartState()

    # Each entry: (state, path_to_state, cost_so_far)
    frontierNodes.push((start_state, [], 0), 0)
    visited = {}  # state -> best cost found so far

    while not frontierNodes.isEmpty():
        state, path, cost_so_far = frontierNodes.pop()

        # If already seen this state with a cheaper cost, skip it
        if state in visited and visited[state] <= cost_so_far:
            continue
        visited[state] = cost_so_far

        # check Goal state: if reached a goal state, 
        # the path built is a complete solution, 
        # so return it.
        if problem.isGoalState(state):
            return path

        # Expand successors
        for successor, action, step_cost in problem.getSuccessors(state):
            new_cost = cost_so_far + step_cost
            if successor not in visited or new_cost < visited[successor]:
                frontierNodes.push((successor, path + [action], new_cost), new_cost)

    # No solution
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
    
    # A* keeps frontierNodes ordered by 
    # "promise": g (that is g cost so far) 
    # plus h (our guess of the remaining cost). 
    # The most promising path is explored first.
    frontierNodes = PriorityQueue()
    start_state = problem.getStartState()

    # Each entry: (state, path_to_state, cost_so_far)
    start_cost = 0
    start_priority = start_cost + heuristic(start_state, problem)
    frontierNodes.push((start_state, [], start_cost), start_priority)

    # state -> best g-cost found so far
    visited = {}

    while not frontierNodes.isEmpty():
        state, path, cost_so_far = frontierNodes.pop()

        # If already seen this state with a cheaper cost, skip
        if state in visited and visited[state] <= cost_so_far:
            continue
        visited[state] = cost_so_far

        # check Goal test: if reached a goal state, 
        # the path built is a complete solution, 
        # so return it.
        if problem.isGoalState(state):
            return path

        # For the current state, look at every legal neighbor (successor).
        for successor, action, step_cost in problem.getSuccessors(state):
            # total cost to reach this successor via the current path
            # cost_so_far is the true total path cost of the path built so far
            new_cost = cost_so_far + step_cost             
            # f(successor) = g(successor) + h(successor):
            #   priority combines the real cost so far (new_cost)
            #   with our heuristic guess of the remaining cost from successor.
            priority = new_cost + heuristic(successor, problem)  

            if successor not in visited or new_cost < visited[successor]:
                frontierNodes.push((successor, path + [action], new_cost), priority)

    # No solution
    return []
    "*** END YOUR CODE HERE ***"

# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
