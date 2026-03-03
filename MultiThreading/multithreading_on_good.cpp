#include <cmath>
#include <iostream>

int main()
{
  const int size = 100000000;
  const double delta_angle = M_PI / size;
  double result = 0.;
#pragma omp parallel for reduction(+:result)
  for (int i = 0; i < size; ++i)
  {
    const double angle = (i / 2) * delta_angle;
    if ((i % 2) == 0)
      result += std::cos(angle) * std::cos(angle);
    else
      result += std::sin(angle) * std::sin(angle);
  }

  std::cout << "Final result: " << result << std::endl;

  return 0;
}
