# Frank: copy of Erin with while loop and renamed variables
def fibonacci(count):
    prev, cur = 0, 1
    k = 0
    while k < count:
        prev, cur = cur, prev + cur
        k += 1
    return prev

count = int(input())
print(fibonacci(count))
