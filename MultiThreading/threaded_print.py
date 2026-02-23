#!/usr/bin/env python3

from threading import Thread

def single_thread(thread_number):
  for i in range(1000):
    print(f"Thread {thread_number}: {i}")

if __name__ == "__main__":
  t1 = Thread(target=single_thread, args=[1])
  t2 = Thread(target=single_thread, args=[2])

  t1.start()
  t2.start()

  # the current thread is also a thread
  single_thread(0)

  t1.join()
  t2.join()
