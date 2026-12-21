from collections import OrderedDict, deque
from time import monotonic


class RateLimit:
    def __init__(self, per_user, total):
        self.per_user = per_user
        self.total = total
        self.recent_users = OrderedDict()
        self.recent_requests = deque()

    def allow(self, user_id):
        now = monotonic()
        while self.recent_requests and self.recent_requests[0] <= now - 60:
            self.recent_requests.popleft()
        while self.recent_users:
            oldest = next(iter(self.recent_users.values()))
            if oldest[-1] > now - 30:
                break
            self.recent_users.popitem(last=False)

        if len(self.recent_requests) >= self.total:
            return False
        requests = self.recent_users.get(user_id)
        if requests is not None:
            while requests and requests[0] <= now - 30:
                requests.popleft()
            if len(requests) >= self.per_user:
                return False
        else:
            requests = deque()
            self.recent_users[user_id] = requests

        requests.append(now)
        self.recent_users.move_to_end(user_id)
        self.recent_requests.append(now)
        return True


class DailyBudget:
    """A rolling daily safety budget for external calls in one running instance."""

    def __init__(self, limit):
        self.limit = limit
        self.entries = deque()
        self.used = 0

    def reserve(self, cost=1):
        now = monotonic()
        while self.entries and self.entries[0][0] <= now - 86400:
            _, expired_cost = self.entries.popleft()
            self.used -= expired_cost
        if self.used + cost > self.limit:
            return False
        self.entries.append((now, cost))
        self.used += cost
        return True
