import numpy as np

# here we divide by 2*m so take care when compare between it and skit-learn as they divide by only m in squared error
def compute_cost(X,y,w,b):
    m=X.shape[0]
    total_cost=0
    for i in range(m):
        predicted=np.dot(X[i],w)+b
        loss=(predicted-y[i])**2
        total_cost+=loss
    
    return total_cost/(2*m)

def gradient(X,y,w,b):
    m,n=X.shape
    dw=np.zeros(n)
    db=0

    for i in range(m):
        predicted=np.dot(X[i],w)+b
        loss=predicted-y[i]

        for j in range(n):
            dw[j]=dw[j]+loss*X[i,j]

        db=db+loss

    return dw/m,db/m



def gradient_descent(X,y,w,b,num_iterations,alpha):
    cost_history=[]
    m,n=X.shape

    for i in range(num_iterations):
        dw,db=gradient(X,y,w,b)
        w=w-alpha*dw
        b=b-alpha*db
        iteration_cost=compute_cost(X,y,w,b)
        cost_history.append(iteration_cost)

    return w,b,cost_history








