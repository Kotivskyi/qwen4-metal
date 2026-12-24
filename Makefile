CXX := clang++
FLAGS := -Ibuild -arch arm64 -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation
COMMON := src/model_format_iq.hpp src/sam_lookup.hpp build/words.inc

.PHONY: all
all: build/greedy build/wide build/sampled

build/greedy build/wide: src/greedy.hpp
build/sampled: src/sampled.hpp

build/%: src/%.mm $(COMMON)
	$(CXX) $(FLAGS) $< -o $@

build/words.inc:
	@echo "Run python tools/prepare.py --download first." >&2
	@exit 1
