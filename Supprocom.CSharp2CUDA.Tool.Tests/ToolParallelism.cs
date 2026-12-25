// The tests wait on processes of their own, so more of them than there are processors can run at once.
[assembly: Xunit.CollectionBehavior(MaxParallelThreads = -1)]
