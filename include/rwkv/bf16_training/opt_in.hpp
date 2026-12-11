#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>

// Experimental training modes require an explicit affirmative value.
inline bool rwkv_training_opt_in(const char *name) {
  const char *raw = std::getenv(name);
  if (!raw || !*raw)
    return false;
  std::string value(raw);
  for (char &c : value)
    if (c >= 'A' && c <= 'Z')
      c += 'a' - 'A';
  if (value == "0" || value == "false" || value == "off" || value == "no")
    return false;
  if (value == "1" || value == "true" || value == "on" || value == "yes")
    return true;
  throw std::invalid_argument(std::string("invalid boolean value for ") + name);
}
