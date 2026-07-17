import random


class FaultScheduler:


    def __init__(self):

        pass


    def get_fault(self, iteration):


        # curriculum

        if iteration < 500:

            return "healthy", None


        elif iteration < 1500:

            fault=random.choice(
                [
                "weak",
                "noisy"
                ]
            )


        elif iteration < 3000:

            fault=random.choice(
                [
                "weak",
                "dead",
                "stuck"
                ]
            )


        else:

            fault=random.choice(
                [
                "dead",
                "stuck"
                ]
            )


        return fault, "random"
