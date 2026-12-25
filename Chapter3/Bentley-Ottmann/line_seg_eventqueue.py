"""
Python classes for Event and EventQueue for the Bentley-Ottmann algorithm.

Contact:
Ningchuan Xiao
The Ohio State University
Columbus, OH
"""

from point import *

class Event:
    """
    An event in the sweep line algorithm. Each Event object
    stores the event point and the line segments associated with the
    point.
    """
    def __init__(self, p=None):
        self.edges = []     # line segments associated with the event
        self.p = p          # event point
    def __repr__(self):
        return "{0}{1}".format(self.p,self.edges)
        
class EventQueue:
    """
    An event queue in the sweep line algorithm. 
    """
    def __init__(self, lset):
        """
        Constructor of EventQueue.
        Input
          lset: a list of Segment objects. The left point of
                each segment is used to create an event
                线段对象集合list，每条线段的左端点将被用来创建event
                注意：此处的lset中的l为list的首字母。
                在其它地方有的l表示left的首字母。算法作者没有区分left或list的l，阅读该算法容易产生混淆。
        Output
          A sorted list of events as a member of this class
          将event排好序的event队列。
        """
        if lset == None:
            return
        self.events = []
        for l in lset: #遍历
            e0 = Event(l.lp)   #定义一个event对象实例，该event的端点是线段集lset中的某一个线段的左端点，此处的l.lp中的lp是leftpoint的所系，l是left的首字母。
            inx = self.find(e0) #在队列中查找是否已经有该实例
            if inx == -1: #如果队列中没有该实例
                e0.edges.append(l)  #将当前线段增加到刚定义的event示例e0的线段数组中。使该event成为一个完整的event，即包含了左端点和改端点对应的线段
                self.events.append(e0) #将刚定义好的event增加到event队列中。
            else:
                self.events[inx].edges.append(l) #如果队列中已经有该实例了，那么直接将该线段l增加到该event的edges数组中。
            e1 = Event(l.rp) #新定义一个线段l右端点的event，注意：右端点的event不含该端点所在的线段。后面产生的新的交点event，也不含该交点所对应的线段。只有左端点的event才既有端点也有线段。
            if self.find(e1) == -1: #查询队列中是否已有该右端点的event，如果没有
                self.events.append(e1) #那么将该event添加到event队列中
        self.events.sort(key=lambda e: e.p) #对该队列中的各个event按照点进行排序。点的大小比较，见point类中的比较。

    def add(self, e):
        """
        Adds event e to the queue, updates the list of events
        """
        self.events.append(e)
        self.events.sort(key=lambda e: e.p)

    def find(self, t):
        """
        Returns the index of event t if it is in the queue. 
        Otherwise, returns -1.
        """
        if isinstance(t, Event):
            p = t.p
        elif isinstance(t, Point):
            p = t
        else: return -1
        for e in self.events:
            if p == e.p:
                return self.events.index(e)
        return -1
        
    def is_empty(self):
        return len(self.events) == 0
