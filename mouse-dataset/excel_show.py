import xlrd
import matplotlib.pyplot as plt
if __name__ == '__main__':
    workbook1 = xlrd.open_workbook(r'D:\mouse_code\box\mouse_houglass_box\Excel_test_1.xls')
    workbook3 = xlrd.open_workbook(r'D:\mouse_code\box\mouse_houglass_box\Excel_test_2.xls')
    # workbook5 = xlrd.open_workbook(r'D:\mouse_code\box\mouse_houglass_box\Excel_test_5.xls')

    # 根据sheet索引或者名称获取sheet内容
    sheet1 = workbook1.sheet_by_name('My Worksheet')
    sheet3 = workbook3.sheet_by_name('My Worksheet')
    # sheet5 = workbook5.sheet_by_name('My Worksheet')
    epoch_list=[]
    for j in range(50):
        epoch_list.append(j)
    for i in range(9):
        a1= (sheet1.cell(i, 0).value.encode('utf-8'))
        a1= a1.decode()
        a1 = a1.strip('[')
        a1 = a1.strip(']')
        a1 = list(map(float, [i for i in a1.split(',')]))
        a3= (sheet3.cell(i, 0).value.encode('utf-8'))
        a3= a3.decode()
        a3 = a3.strip('[')
        a3 = a3.strip(']')
        a3 = list(map(float, [i for i in a3.split(',')]))
        # a5= (sheet5.cell(i, 0).value.encode('utf-8'))
        # a5= a5.decode()
        # a5 = a5.strip('[')
        # a5 = a5.strip(']')
        # a5 = list(map(float, [i for i in a5.split(',')]))

        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        plt.title('关节'+str(i))

        plt.plot(epoch_list,a1 ,label="k=1")
        plt.plot(epoch_list, a3, label="k=2")
        # plt.plot(epoch_list, a5, label="k=5")
        plt.legend()
        plt.savefig("wsh_acc_"+str(i)+'.png')
        plt.show()
