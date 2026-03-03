#include <iostream>
#include <thread>

void single_thread(int thread_number)
{
  for (int i = 0; i < 1000; ++i)
  {
    std::cout << "Thread " << thread_number
      << ": " << i << std::endl;
  }
}

int main()
{
  std::thread t1(single_thread, 1);
  std::thread t2(single_thread, 2);
  single_thread(0);

  t1.join();
  t2.join();

  return 0;
}
