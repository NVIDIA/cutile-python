- Fixed compiler discovery when NVIDIA Python packages are installed across multiple
  directories. cuTile now finds the pip-installed ``tileiras`` in later directories
  and warns if the compiler packages are installed but no executable is found.
